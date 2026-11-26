# Changelog

Versions are those of the CMake project (`project(... VERSION ...)` in `CMakeLists.txt`),
which the example programs and the firmware print. The model format and the distributed
protocol have their own version numbers (`doc/file_format.md`, section 2;
`doc/distributed_protocol.md`, "Protocol versions"). The Python packages under `nmcm/` are
versioned separately.

## Unreleased

### The use by hand: a guide with four examples, an application of your own in the board firmware, a landing page that describes the use (2026-11-26)

- **New: `examples/own_model`, a model of your own from PyTorch to a device, by hand.** Four
  scripts design a model in PyTorch, train it, save it, export it and write samples for the
  device, one for each kind of task: `vision.py` (a small convolutional network for pictures),
  `timeseries.py` (a GRU for windows of a motion sensor), `regression.py` (one quantity from four
  readings) and `clustering.py` (the assignment to clusters that k-means found on the PC, as a
  `Linear` layer with `Softmax`). They make their data themselves, and in each of them the
  device meets data that changed after the training on the PC (a camera turned, a sensor on its
  side, a sensor that aged, a cluster that moved), so that the retraining on the device has
  something to learn. `device/run_model.cpp` is every call of the runtime in the order a device
  makes them (validate, read the newest checkpoint, plan the memory, initialise, infer, retrain
  in micro batches, commit a checkpoint) and is the same file in the program on the PC
  (`main_host.cpp`) and in a firmware (`firmware_app.cpp`). `device/embed.S` links the files of
  a model into the program with `.incbin`. The directory's `README.md` is the guide: ten
  sections with every command and its output, the table of which loss fits which last layer,
  what the four models need in flash and RAM, a board of the repository and hardware of your
  own, and a list of the messages one meets on the way.
- **New: an application of your own in the firmware of every board.** `-DEDGEIST_BOARD_APP=custom`
  with `-DEDGEIST_BOARD_APP_SOURCES=<files>` builds the firmware with your sources in place of
  the shared application; one of them defines `edgeist_app_run()`
  (`boards/common/cmake/EdgeistFirmware.cmake`, `EdgeistEspIdf.cmake`). Until now a model with
  another input than the 784 values of MNIST reached a board through `train_compare`, the
  sensor application or the demo dashboard. `examples/own_model/firmware.cmake` holds the
  settings of the example as a script for `cmake -C`.
- **Changed: the exporter's command line says why it cannot load a model** whose class is defined
  in the script that saved it (`torch.save(model, path)` names the class by its module, there
  `__main__`): the message names the two ways out instead of ending in a traceback.
- **Changed: `README.md` describes how Edgeist is used.** After the acknowledgement it goes from a
  PyTorch model to a microcontroller in six steps with code (design and train, save and export,
  check and see the memory, link the files in, the calls for inference, retraining and
  checkpoints, a board of the repository or your own hardware), then lists what is supported,
  the boards, the examples and the pages. Nothing on it needs a dashboard. What it carried before
  moved to the new `doc/verification.md`: the table of what was executed (with a row for the new
  example), the limits, and the account of what ran since which day, now a table.
- **New: `doc/dashboards.md`**, one page for the three dashboards: the use by hand and with a
  dashboard side by side, which page is for what, what they need (the lab file), a first run
  with the demo dashboard, how their model files and firmware builds lead back into code of
  your own, and what they are not. The landing page links it.
- **Documentation.** `doc/README.md` (the index and its table of questions), `doc/testing.md`,
  `doc/stm32h563zi.md` (the settings `EDGEIST_BOARD_APP` and `EDGEIST_BOARD_APP_SOURCES`),
  `boards/README.md`; references to the moved table in `doc/roadmap.md`, `doc/restore_plan.md`
  and `doc/next_version_plan.md`. In German: a section in the quick start (10 pages), a section
  in the handbook's chapter on inference and one in its chapter of changes (145 pages), the
  setting in the porting guide, a note in the thesis brief.
- **Tests**: `edgeist_own_model_vision`, `_timeseries`, `_regression` and `_clustering` (the
  device program with the models of the repository linked in, with a second start as after a
  reset: 107 tests in the host presets, 92 without training); `examples/own_model/tests` (3 tests:
  the scripts, the device program on what they wrote, the exporter's command line against a
  script; a step of the workflow); one test of the new message in `nmcm/tests` (306). The firmware
  job of the workflow builds the example as the application of the NUCLEO-H563ZI.
- **Checked** on a PC: the four scripts with PyTorch 2.15; the five host presets without a warning;
  the calls the guide shows, as a program of their own; an inference-only variant with the weights
  read from flash; on a clean export of the tree the commands of the workflows (lint, `host-release`
  with 107 tests, the six Python suites with 306, 118, 58, 21, 96 and 3 tests, the release firmware
  of the six Arm boards and three variants of the NUCLEO-H563ZI, among them the new one with the
  example as its application).
- **Checked on a board**: the firmware with the example as its application on a FRDM-MCXN947
  (Cortex-M33, 150 MHz), with each of the four models: flashed, run, reset, run again. Every line
  of its console is the line of the program on the PC, with the same shares and losses (the
  vision model: 0 of 45 right, 5.4325 to 0.0810 in the retraining, 45 of 45). One inference takes
  8.71 ms (vision), 3.18 ms (time series), 0.30 ms (regression) and 0.18 ms (clustering). After
  the reset the weights come from checkpoint generation 1 and the model is right at once. The
  board got its default firmware back.
- **Fixed, found by that run**: after a reset the device program compared the outputs of the
  retrained weights it had loaded from its checkpoint with the outputs the PC had computed with
  the weights of the firmware, and ended with "the outputs differ from those of the PC". It
  compares only while it runs the weights of the firmware, and says so otherwise. On the PC the
  case could not occur, since the simulated flash was new in every run: `--restart` of the
  program now runs a second start on the same flash, and the tests use it.
- **Built**, without a compiler warning: the firmware with the example as its application for
  eleven of the thirteen boards (the six Arm boards, the Wemos LOLIN32, the CodeCell C6, the
  Heltec WiFi Kit 8, the Sipeed M0S Dock and, cross, the Raspberry Pi Zero W); the runtime as a
  part of a separate CMake project for the PC, a Cortex-M33, a Cortex-M4 and a Cortex-M0+.
- **Not checked**: the example on the other boards (built for ten of them, run on none); the
  scripts with PyTorch 2.8, the version of `requirements.txt` that the workflow installs.

### Published as a branch: the lab's hardware and the vendors' binaries are not in it (2026-11-26)

- **The branch is on GitHub.** `feat/models-boards-cluster` was pushed to `fhooe/Edgeist` and is
  proposed for `main` as a pull request: the 13 commits of the restored features, and on them the
  commits of this version. Before that its history was rewritten once for the three points below;
  the 13 commits of the restored features are as they were.
- **Changed: the hardware of a lab is not in the repository.** The lab files, some tests, comments
  and pages named the serial numbers of the lab's debug probes, serial ports with a serial number
  in their name and the MAC addresses of its boards. They carry placeholders now, in every commit
  of the branch. A lab keeps its own values beside the lab files, in
  `examples/train_compare/lab.local.json`, which Git ignores: `boards/common/tools/lab_file.py`
  lays its fields over the boards of the same name, and every tool that takes a lab file reads it
  that way (`cluster_test.py`, the showcases, the three dashboards, `net_addresses.py`).
  `lab.local.json.example` is a start. Without the file a tool flashes through a probe that no
  probe answers to; listing, checking and building need none. The tests turn the local file off
  (`EDGEIST_LAB_LOCAL` set to nothing).
- **Changed: binaries of a vendor are fetched, not carried.** The firmware of the WLAN chip of the
  PSOC Edge E84 AI Kit (CYW55513) and the four WLAN libraries of Bouffalo for the Sipeed M0S Dock
  are out of every commit. `boards/psoc-edge-e84-ai/tools/fetch_drivers.py`, which already fetched
  Infineon's libraries under its end user licence, and the new
  `boards/sipeed-m0s-dock/tools/fetch_drivers.py` fetch them from the vendor's repository at the
  release the board was written for and check every file against `drivers/fetched.sha256`
  (`boards/common/tools/vendor_files.py`). Without the files CMake stops and names the script.
  **To do after cloning or updating:** run the script of a board once before its first build.
- **Removed: three German snapshot PDFs of 2026-11-18** (the state before and after this version,
  a guide to `train_compare`), which had no sources. The other PDF files of `doc/de` are in the
  branch once, built from the sources of its last commit; earlier commits carry the sources only.
- **Documentation.** The index of `doc/` lists the tools of the lab (the dashboards) and the
  German short guide to the demo dashboard, the PSOC Edge kit, the Sipeed M0S Dock and the lab
  bridge; `README.md` introduces the demo dashboard and has rows in its verification table for the
  sensor application with the gesture showcase and for the dashboards; `boards/README.md` lists
  the control dashboard among the tools and the PSOC Edge kit among the builds; the two pictures
  of the short guide that showed the sections of the page are taken from the shipped profile.
  Sentences that named files of one working folder (`.claude/launch.json`) are gone.
- **Tests**: six for the local file in `examples/train_compare/tests` (118 in that suite).
- **Checked** before the push: no real identifier in any file version of the branch, searched in
  every spelling; both fetch scripts against the vendors' repositories (every sum as in the
  manifests, which are the sums of the files carried before), and the firmware of both boards
  built with the fetched files; on a clean export the lint job, the `host-release` preset (103
  tests), the five Python suites (305, 118, 58, 21 and 96 tests) and the release firmware of the
  six Arm boards.
- **Not checked**: a tool on the boards with a `lab.local.json`; the workflows on GitHub, which
  run for the first time with the pull request.

### The demo dashboard's page: one section at a time, drawn in place; a change of the classes says what to do (2026-11-25)

- **Changed: the sections of a profile are an accordion.** *Profile*, *Data sources*, *Model*,
  *Processing nodes*, *Data sinks*, *Checks*, *Deploy*, *Training* and *Weights* are numbered
  bars; one is unfolded at a time, with larger fields and letters, and a click on another one
  opens it and closes the one that was open. A folded section says in a line what it holds and
  carries a mark where something is to do (*changed*, *has to be created again*, *1 error*,
  *done*, *connected*); the marks of the head line open *Checks* and *Deploy*; the open section
  is remembered over a reload. A deploy opens *Deploy*.
- **Fixed: every answer of the server took 44 ms longer than the work behind it.** Its headers
  and its body were two writes; on the kept connection of the page (HTTP/1.1) the second waited
  for the acknowledgement of the first (Nagle's algorithm) and the browser waited with that
  (delayed acknowledgement). The handler now sends an answer in one piece and without waiting
  (`wbufsize`, `disable_nagle_algorithm`): 0.3 to 1.4 ms for `/api/live`, `/api/models` and a
  stylesheet, 6 ms for `/api/state`.
- **Changed: the page changes only what differs.** A section is still drawn as HTML from the
  state, but the HTML is brought into the page node by node (`morph()` in `static/app.js`): an
  element that stays keeps the pointer over it, the focus, what is being typed, how far it was
  scrolled and what was unfolded, and a bar grows to its new length instead of jumping. Before,
  a section whose HTML changed was replaced as a whole: the Training section, 708 elements, with
  every window of the head. The Training section is drawn in parts, a part that did not change
  is not looked at, only the open section is drawn, the lists of the page load side by side, and
  a page nobody looks at asks nothing. On the same session: a redraw 1.0 ms instead of 3.9 ms
  (the longest 2.3 instead of 5.1 ms), no element replaced; the page complete 277 ms after its
  address was entered instead of 551 ms. The boards are looked for at most once a second.
- **New: a change of the classes says what to do.** A model has one output per class. *+ class*
  on a profile with a model left "the profile needs 16 inputs and 4 outputs" in small letters and
  "The model has 3 outputs, the profile names 4 classes" under *Checks*. Now a box below the
  classes says that the model has to be created again and that its weights then start anew, and
  offers *Create it again for 4 classes* (one click: the same layers, the output layer with one
  output more), *Edit its layers first…* and *Back to its 3 classes*; the section carries the
  mark *has to be created again*, and the finding under *Checks* says the same. In the layer
  editor the classes are fields in the row of `Softmax` (names, *+ class*, *×*), and the button
  says *Create the model for 4 classes*.
- **Tests**: 96 in the dashboard's suite: answers on a kept connection that do not wait (the test
  fails with the handler as it was), the boards looked for once a second, the finding about the
  classes. The page has no automated test; it was tried in headless Chromium against a copy of
  the dashboard with a stand-in head (typing survives a redraw, fields, lists, the layer editor,
  the folds, a change of the classes) and with clicks in the browser pane of the Claude desktop
  app.
- **Fixed: a page said that the dashboard does not answer long after it answered again.** A page
  that is open while the server is started again showed *The dashboard does not answer* until
  its user did something, and scrolled to the top of the page with every question that failed
  (one every three seconds). It now scrolls to the message once, says that it goes on by itself,
  and takes the message away with the first answer; the Training section offers *Connect to the
  head* again. What a restart costs (the session and its curves; not the book, the profiles or
  the weights) is in the dashboard's README, *When the dashboard is started again*.
- **Checked on the running dashboard (2026-11-26)**, after its server was started again under a
  session of its user (closed over the API first, opened again from the page): the head the
  same before and after (the CRC of its weights, 248 optimizer steps, generation 1), the summary
  of the book the same value for value (eleven measurements); `/api/live` with the session in
  0.45 ms on a kept connection, `/api/state` in 1.5 ms, or 7.7 ms when the boards are looked for
  afresh; 27 redraws in 10 s of 0.7 ms each (the longest 1.5 ms), no element of the Training
  section added or taken away; *+ class* on the user's profile brought the box and the new
  finding, *Back to its 5 classes* took them away.
- **Not checked**: a guided session with the new page; the page on a narrow screen.

### The demo dashboard counts what was taught; *Build and flash…* works in an embedded browser (2026-11-25)

- **Fixed: *Build and flash…* did nothing** in the browser pane of the Claude desktop app, where
  the page was used: no message, no deploy, while *Build only* worked. The page asked with the
  browser's `confirm()`, and that browser answers `confirm()` and `prompt()` with "cancel" at
  once without showing anything. The same held for *Forget…*, *Flash the nodes…*, *Save as…*,
  deleting a profile and leaving unsaved changes. The page now asks in a dialog of its own
  (`ask()` in `static/app.js`, `<dialog id="ask-dialog">`), as the control dashboard does. The
  question of *Build and flash…* names the boards with their jobs and says what happens to the
  weights the nodes hold: the factory weights of the new firmware, or, with *keep the weights
  the nodes hold*, their last checkpoint. Why it went unnoticed: the deploys of this page had
  been started through its API, or from a script that replaced `confirm()`; no test pressed the
  button in that browser. Pressed there now: the dialog, then the deploy (two boards, 37 s).
- **Fixed: a click could get lost.** A section of the page is drawn again when its content
  changes, which replaces its buttons, and the Training section changes with every window of the
  head: a click that was pressed on a button and released on its replacement was no click. The
  page draws nothing while a mouse button is down and catches up on release.
- **New: the sensor application counts every measurement** (`boards/common/app/app_sensors.cpp`).
  A measurement is what the head took while one class was taught, from `label <k>` to `label
  off`: its length by the head's clock, the samples of every taught stream, the windows the model
  was trained with (and the kept windows of the other classes trained along), and of every
  channel the mean, the standard deviation, the smallest and the largest sample in the unit of
  the channel (`ChannelStatistic` in `sensor_window.hpp`: running mean and squared differences,
  so a long measurement keeps its digits in a float; 368 bytes of RAM for a head with its own
  sensors). New command: `measured` (the measurement that is open or was closed last), and
  `measured mean|dev|min|max [<stream>]` (one statistic of every channel). A worker and a source
  do not have it. `label <k>` sent twice for the same class leaves the open measurement as it is.
  `boards/common/tools/sensor_teach.py <board> measured` prints the measurement with its four
  statistics.
- **New: the Training section of the demo dashboard shows what was recorded so far.** After
  every class it had taught, the session asks the head for the measurement and writes it into a
  **book** on the PC (`recordings.py`, `<data>/recordings/<head>-<model image>.json`: one per
  head and model, whatever profile was open). The page draws the book, connected or not: tiles
  (measurements, samples, windows, total time, the longest and the shortest measurement, the mean
  length), a bar for every class, a bar for every measurement in the order they were taken (pale
  while not saved, a dashed line at the mean), and for every channel on an axis of its own the
  range, the mean and the deviation of every class; both pictures also as tables. The book
  follows the weights: *Save* marks the measurements as saved; a head that starts again (it
  counts its optimizer steps from 0) loses the ones that were not; *Forget* and a deploy that
  starts the nodes from the factory weights empty it; *Empty the book…* does so by hand. With a
  firmware that does not know `measured` the PC counts instead (time, windows from the stream,
  samples as time times rate) and the page says that the channels need a deploy.
- **API**: `GET /api/live` and `POST /api/check` carry `recorded` (the summary of the book);
  `POST /api/recorded/clear`. The session's state says whether the head counts
  (`counts_measurements`).
- **Tests**: `tests/test_sensor_teaching.cpp` (a channel of a measurement; a measurement of
  60,000 samples near 1013 hPa keeps its deviation of 0.036 hPa); the dashboard's suite has 94 tests
  (`test_recordings.py` new; the session's bookkeeping in `test_link.py`; the book through the
  API and a deploy that empties it in `test_api.py`). The stand-in board of these tests counts
  measurements as the firmware does.
- **Run on the boards on 2026-11-25** (CodeCell C6 as head, PSOC Edge kit as worker, WLAN): five
  measurements of 4 to 15 s counted by the head (151, 101, 200, 125 and 375 samples at 25 per
  second; 12, 9, 17, 10 and 31 windows) and drawn by the page, the board lying still; the nodes
  flashed again without saving: the five measurements left the book with the reason. The weights
  the nodes held before these tests were saved first and are what the nodes run again (the same
  CRC-32 on both). Firmware built without a warning: the sensor application alone, without
  training, as a source, as a head and as a worker (FRDM-MCXN947, NUCLEO-H563ZI, PSOC Edge,
  CodeCell C6). Not checked: a session with movements done by a hand in this view; several
  streams (their channels are told apart by the stream in the tests only); the PC counting for a
  head that does not, on a board.

### The displays show the recognised class only; the demo dashboard gets a layer editor (2026-11-25)

- **Changed behaviour: a board with a display shows the class a model recognises, and nothing
  else.** Until now the MCBSTM32F200 and the Heltec WiFi Kit 8 logged every status line of the
  network: addresses, the progress of tests, the steps of a session, and among them the class of
  a sensor or camera application. Now:
  - A board that runs a model sends the class of every stream as a **result**:
    `edgeist_net_result(stream, label, per_cent)` (`boards/common/include/edgeist_net.h`), a UDP
    broadcast to port 7010 with the line `class<TAB>stream<TAB>label<TAB>per cent`, when the class
    changes and again every 2 s. The sensor application and the camera application send their
    classes this way; the status line `Sensoren: Kippen 93 %` (and `Kamera: ...`) is gone.
  - Every board keeps the newest result of up to four streams, told apart by sender and name
    (`boards/common/firmware/edgeist_results.c`, `edgeist_results.h`), and hands its rows to the
    new optional board function `board_display_rows()`: one stream gives two rows, the label and
    `93 %`; several give a row each, `c6: Kippen 93 %`. A result not heard of for 10 s leaves the
    table.
  - The two display boards show these rows in large letters: three or two times the font on the
    TFT of the MCBSTM32F200 (`display_rows()`), double size on the OLED of the Heltec
    (`ssd1306_text_row2()` in the common SSD1306 driver). Status lines go to their console
    (`board_status_line()`), the Heltec no longer shows its address.
  - **Removed**: the log of status lines on the displays with its code (`display_log()` of both
    boards, the Heltec's header with its address) and the board function
    `board_status_address()`, which only that header used; a board that defined it can drop it.
    There is no build that brings the log back.
  - On the PC: `boards/common/tools/net_status.py --result 93 Kippen` sends a result to try a
    display; the three dashboards keep results apart from status lines and show what a display
    shows.
  - **On the boards**: both display boards were flashed that afternoon, as sinks from the demo
    dashboard (64 s for the two). The Heltec WiFi Kit 8 found its OLED, joined the lab's WLAN and
    showed the class the CodeCell C6 sent: its user looked and confirmed it. The MCBSTM32F200
    found its display controller; once its Ethernet cable was plugged in it got its address and
    showed the same class in letters three times the size of the font (`Kippen`, `48 %`), which
    its user confirmed as well. Several streams were tried with two results sent from the PC
    beside the one of the C6 (`net_status.py --result 93 --stream pc1 --keep 300 Kippen`, and
    `pc2` with `Schütteln`): both displays showed three rows, `Ruhe 45 %`, `pc1: Kippen 93 %`
    and `pc2: Schütteln 71 %`, the MCBSTM32F200 twice the size of the font, the Heltec in its
    small font (confirmed by a look at both); 15 s after the last of the two the RAM of the
    MCBSTM32F200 held the one class in large letters again. With no board sending a class (the
    C6 without power) both displays went to their state without one; their user tried it later that
    day and confirmed it. Before that, without the boards:
    both build without a warning (MCBSTM32F200: 129,688 of 131,072 bytes of RAM), the head's
    results were read in the network (every 2.4 s from a cluster of two boards), a CodeCell C6
    with the new firmware printed a status line and kept a result out of its status lines, and
    the rows and the double-size text are tested on the PC (`edgeist_display_results_tests`).
- **Demo dashboard** (`boards/common/tools/demo_dashboard`):
  - **Fixed: *Build only* and *Build and flash…* were greyed out** for every profile that was
    not saved or had unsaved changes, with only a faint line saying why; that was the state of
    the page after it loaded and after every change. A deploy now takes the profile as the page
    shows it: the server saves it first (in its file, or under a name made from the profile's
    name; `Profiles.keep()`), and the buttons are there whenever the checks have no error. What
    still stops a deploy is said in a marked line under the buttons.
  - **Only connected boards can be chosen** as sources, nodes and sinks: connected is in the
    network or on a USB port of this PC. A board of an opened profile that is not connected is
    marked, and *Build and flash…* names it and waits for it (*Build only* needs no board); the
    server refuses such a flash too.
  - **The layer editor**: a model is defined as a list of layers, each with its type and its
    settings (`Linear`, six activations, `Conv2d`, `AdaptiveAvgPool2d`, `Flatten`, `Dropout`,
    `GRU`, `LSTM`, `Softmax`); layers are added, moved, changed and taken out, the server says
    after every change what each layer gives and names a layer that does not fit
    (`POST /api/models/preview`), and *Edit its layers…* opens the layers of the profile's model.
    A definition is `{"kind": "layers", "layers": [...], "seed": 1}`; the four short forms of the
    first version give the same files as their layers. `MaxPool2d` is not offered: the model
    format stores one kernel size for it, so it cannot pool over time alone (found by a test).
  - The page shows what a display of the network shows, beside the status lines; the tests no
    longer send their status lines into the network of the PC.
  - **Fixed: the request after *Disconnect* or *Stop* could fail** (the server answered 501).
    The page keeps its connection, and the body of a request the server had no use for stayed on
    it and was read as the start of the next request. The server now takes every body off the
    connection.
- **A short guide in German** through one whole run on the page, with pictures:
  `doc/de/edgeist_demo_dashboard_kurzanleitung.pdf`.
- **Tests**: 103 per host preset (92 without training): new `edgeist_display_results_tests`. The
  dashboard's suite has 76 tests (layers, preview, a deploy from the page, connected boards,
  display rows).
- **Run on the boards**: a profile put together on the page (CodeCell C6 without its VCNL4040 as
  source, a model from the layer editor, NUCLEO-F767ZI and NUCLEO-H563ZI as nodes, no display)
  was built, flashed (45 to 62 s for the three boards), taught in guided sessions and saved, its
  weights collected; three times, two of them through clicks on the page.

### Demo dashboard; the sensor application over several boards (2026-11-25)

- **New: the demo dashboard** (`boards/common/tools/demo_dashboard`, port 8092), a third web page
  beside the showcase dashboard and the control dashboard. A demonstration is a **profile**:
  data sources (boards with sensors and the channels that are used), processing nodes (the boards
  that run the model and the layers of each) and data sinks (boards with a display; the page
  itself always), with the model, the classes and the training. A profile is opened, changed and
  saved under another name; the gesture showcase is shipped as three
  (`examples/gestures/profiles`: on one board, one model split over the CodeCell C6 and the PSOC
  Edge E84 AI Kit, and both as sources of raw values for NUCLEO-F767ZI, NUCLEO-H563ZI and
  FRDM-MCXN947). The page checks a profile while it is put together (the model against the
  sources and the classes, every node against its board, whether every node can keep the trained
  weights), builds and flashes it (`deploy.py`, with the functions of `cluster_test.py`), leads
  through teaching, checking and saving (the boards compute, the PC only tells the class), and
  reads the weights and biases from the nodes (*Collect from the nodes*) and flashes them again.
  A model is defined on the page (MLP, convolution over time, GRU, LSTM; written with the
  exporter's graph builder and NumPy), loaded from two files or from the repository, and kept
  after a training.
- **The sensor application** (`boards/common/app/app_sensors.cpp`, new `sensor_streams.hpp`):
  - **A board as a source** (`EDGEIST_BOARD_SENSOR_ROLE=source`): it reads its sensors and sends
    every sample as a datagram to the board at `EDGEIST_BOARD_SENSOR_TARGET` (UDP 7014); no model.
  - **Samples from other boards** (`EDGEIST_BOARD_SENSOR_SOURCES`, as `local,psoc:6`): a node
    takes one sample of every source per tick of its own clock, from a queue per source that
    repeats the newest sample when none waits and leaves out the oldest when more than three do.
    `EDGEIST_BOARD_SENSOR_FUSION`: all sources side by side in one window (`fused`), or a window
    per source through the same model (`separate`). `EDGEIST_BOARD_SENSOR_CHANNELS` names the
    channels of a board that are used.
  - **A node of a cluster**: with `EDGEIST_BOARD_PEERS` the application runs its layers of the
    model, as the default application does: node 0 takes the samples and leads the workers
    through inference and training, `save` commits on every node, `forget` gives every node the
    weights of its firmware. A worker that does not answer is waited for and the session started
    again, every node on its last checkpoint. Before, the application ran on one board only (the
    build refused `EDGEIST_BOARD_PEERS`).
  - **A board that cannot keep the weights** (its checkpoint slot is smaller than the trainable
    image) runs the model all the same, says `persistent=0`, and `save` is refused with the
    reason. Before, the application stopped at start.
  - New commands: `weights <offset> <bytes>` (the trainable image as hex, on every node),
    `sources` (what arrived of every source), `label <k> <stream>` (teach with one stream).
    `info` also says `role`, `node`, `layers`, `model`, `trainable`, `own`, `crc`, `persistent`,
    `capacity`, `kept`, `fusion`, `streams`, `sources` and `cluster`; a worker and a source
    answer it too.
  - New settings for the training: `EDGEIST_BOARD_OPTIMIZER` (`sgd`, `momentum`, `adam`),
    `EDGEIST_BOARD_BPTT_WINDOW` and `EDGEIST_BOARD_CLIP_NORM`; `EDGEIST_BOARD_FROZEN_PREFIX` now
    also in this application. Models with LSTM, GRU and convolution layers can be taught.
  - The memory for sources follows the build: a board alone with its own sensors takes none
    (the FRDM-MCXN947 has 3 KiB of RAM left with the default arena).
- **Network layer**: datagrams between boards, `edgeist_net_datagram_open()`, `_receive()` and
  `_send()` (`edgeist_net.h`), on lwIP without an RTOS and on the socket stacks. lwIP gets seven
  UDP control blocks instead of five: with DHCP, echo, announcement, status lines and commands a
  board on DHCP had none left.
- **Distributed library**: `Coordinator::push_trainable(offset, bytes)` writes a range of node
  0's trainable image to the workers that hold it, for weights that did not come from the
  session's training.
- **`edgeist-plan-model describe`** (the control dashboard's planner) lists the blocks of the
  trainable image, layer by layer (`"blocks"`).
- **Tests**: `edgeist_sensor_streams_tests` (the datagram of a sample, the queue between a source
  and a node, the settings); `test_weights_from_outside_reach_every_node` in the distributed
  tests; `boards/common/tools/demo_dashboard/tests` (59 tests against stand-in boards on the
  loopback interface, a step of the workflow).
- **Run on the boards on 2026-11-25**: the three shipped profiles, flashed from the dashboard
  (five boards in 70 s once built); a window through CodeCell C6 and PSOC kit over WLAN in 9.6 ms,
  through three Ethernet boards in 0.6 ms; fused and separate sources; a model whose weights do
  not fit the checkpoint slot of the NUCLEO-H563ZI (refused `save`, weights collected, nodes
  flashed with them, the same CRCs afterwards); resets of a worker and of the head (the session
  back after 3 to 5 s, weights and generation of the checkpoint); a convolution and a GRU model
  of the form on the CodeCell C6. Not checked: the displays, a session with movements done by a
  hand. Numbers in `boards/common/tools/demo_dashboard/README.md`.

### Gesture showcase; the sensor application learns classes one after the other (2026-11-24)

- **New: `examples/gestures`**, the showcase S1 of `doc/roadmap.md`: a board with a motion
  sensor (CodeCell C6, or the PSOC Edge E84 AI Kit) learns to tell lying still, tilting and
  shaking apart, 15 s each, and the displays of the MCBSTM32F200 and the Heltec WiFi Kit 8 show
  the class by its name. `prepare.py` builds the sensor application with the showcase's settings
  and flashes it (`--display`: a display board's default firmware; `--restore`); `run.py` finds
  the board, leads through teaching, checking and saving with a countdown, sends the steps as
  status lines and writes the share of recognised windows and the times to `build/gestures`.
- **The sensor application** (`boards/common/app/app_sensors.cpp`, new `sensor_window.hpp`):
  - `EDGEIST_BOARD_SENSOR_INPUT=statistics`: the model gets the mean and the standard deviation
    of every channel over a window of `EDGEIST_BOARD_SENSOR_WINDOW` samples (2 x channels inputs)
    instead of the samples. Default `samples`, as before.
  - **Rehearsal**, on by default: the application keeps the newest windows of every taught class
    (`EDGEIST_BOARD_SENSOR_REHEARSAL_BYTES`, 32 KiB of RAM, at most 32 per class) and trains one
    of each other class along with every new window. Before, the class taught last won: in the
    test, the class taught first was recognised in none of its windows. `0` gives the earlier
    behaviour. `forget` empties the kept windows.
  - `EDGEIST_BOARD_LABELS` (or a `labels.txt` next to the model) names the classes, as in the
    camera application.
  - **Changed:** the status line of a change of class is `Sensoren: Klasse 1 46 %` (with a name:
    `Sensoren: Kippen 93 %`) instead of `Sensoren: Klasse 1 (p 0.463)`: it fits a row of the
    Heltec's display. `info` has the fields `input=`, `rehearsal=` and, with names, `labels=`;
    `label <k>` answers with the name.
- **Why** (`tests/test_sensor_teaching.cpp`, the application's teaching with the runtime on
  samples the test makes; 50 sessions, 15 s per class): statistics with rehearsal recognise every
  class in 100 % of its windows in 50 of 50 sessions (learning rates 0.1 to 0.5); without
  rehearsal in none; with the samples as input shaking is recognised in 37 % of its windows.
- **Fixed, PSOC Edge E84 AI Kit:** a checkpoint commit could stop the firmware for good (`save`
  after teaching: 10 of 12 tries). `board/board_qspi.c` switched the SMIF back to memory mode
  before it had finished its last transfer; the next read of the mapped flash never returned.
  It now waits for `Cy_SMIF_BusyCheck()` after every transfer and before every change of mode,
  as the PDL asks: 10 of 10. The default application had not run into it.
- **Fixed:** the MAC check before an ESP board is flashed (`cluster_test.py`,
  `distribute_model.py`) read the wrong line of `esptool read-mac` for an ESP32-C6, which prints
  an 8-byte address as `MAC:` and the one of its WLAN as `BASE MAC:`; the CodeCell C6 could not
  be flashed by these scripts. `net_addresses.esptool_mac()` reads it for both now.
- **Corrected:** `examples/showcase/README.md` said that the runtime adds up the gradients of a
  micro batch; an optimizer step uses their mean (`doc/on_device_training.md`).
- **Tests:** `edgeist_sensor_teaching_tests` and `edgeist_gestures_python_tests` (21 tests of
  `run.py` against a stand-in board; also a step of the build workflow). The host suite has
  101 tests, 90 without training.
- **On the boards** (CodeCell C6 and PSOC Edge E84 AI Kit in the WLAN of the lab bridge, lying
  still): built, flashed and found with `prepare.py`; a class taught in 8 s, saved, recognised
  again after a reset; the status lines arrived at the PC; a window through the model in 0.9 to
  1.0 ms on the C6. **Not done:** a session with the movements done by a hand, and the look of
  the two displays, which were not in the network that day.

### Second review: structure, method and scope; corrections (2026-11-24)

- **The list of open work is extended** (`doc/roadmap.md`): rows E5 to E8 (ONNX, models
  quantised elsewhere, one Python package, the planner at export time) and D5 to D9 (the
  model's type on the wire, more than one sample in flight, the same model on every device,
  who may talk to a node, the division chosen by a tool); new sections 2.7 "Structure of the
  code" (one table of layer kinds, one application with several sources of data, settings at
  run time, the arithmetic as a written contract, drivers of a core family), 2.8 "Libraries
  of functions", 2.9 "Method and quality", 2.10 "Visualisation", 2.11 "Showcases" and 3.4
  (more ways to add a board with less work).
- **New, in German: `doc/de/edgeist_masterarbeit.pdf`** (source `edgeist_masterarbeit.tex`):
  the findings as the task of a master's thesis: answers to the questions of structure,
  boards, libraries, visualisation and showcase; four research questions; eleven work
  packages with procedure, result, criteria and effort; three ways to cut a thesis out of
  them; measures and a schedule.
- **Checked with scripts** (not kept): every path, every `EDGEIST_*` name, every preset and
  every C++ and Python identifier that the documentation names exists in the tree.
- **Corrected, because the state had moved on:**
  - `doc/architecture.md`, `doc/activations.md` and a comment in `activations.hpp` still said
    that `exp` and `tanh` come from the C library and can differ in their last bit; they are
    the runtime's own since 2026-11-23.
  - `examples/train_compare/README.md`: the export and the training with PyTorch were listed
    as not executed (they run in `tests/test_torch.py` since 2026-11-24). Its table of the six
    int8 recipes was measured again: with Adam the bias is identical too, and the loss of a
    step differs by 6.0e-08 (the explanation with `pow` no longer holds: the simulation forms
    the bias correction as the runtime does); the row of MobileNetV2 had older values (now 51
    of 64 correct, loss 0.920).
  - `README.md`, "Verification status": the row "Checkpoints" named the flash driver of the
    STM32H5 as not verified beyond its sector arithmetic; checkpoints have run across resets
    on the boards. `scripts/` is not what the workflows call. The compiler is g++ 14.2.
  - `doc/checkpointing.md` listed one platform driver of ten; `doc/networking.md` and
    `doc/transports.md` did not know the backend for Bouffalo's WLAN; `doc/on_device_training.md`
    and `doc/architecture.md` named `platform/stm32h5` alone.
  - `doc/recurrent_layers.md` ("nothing ran on the board"), `doc/stm32h563zi.md` (the cluster
    "not run on two boards"), `doc/quantisation.md` ("the target has an FPU"),
    `doc/convolution.md` and `doc/exporter.md` described the state before there was hardware.
  - `doc/testing.md` names every group of the 99 tests: the flash layout tests of four more
    families, the echo test, the runs with aligned float access, the flows with
    MobileNetV3-Small and on five nodes.
  - German handbook: the foreword named five boards and one day of measurements; a directory
    in the chapter of changes; the PDF is rebuilt.

### Hardware acceleration of inference: NNLite on the PSOC Edge (2026-11-24)

- **An accelerator interface in the runtime**
  (`runtime/include/edgeist/runtime/inference_accelerator.hpp`): in an inference, the forward
  path of `Linear` and `Conv2d` asks an optional `edgeist::InferenceAccelerator` before it runs
  its kernel. `TrainingConfig::acceleration_policy` chooses between `SoftwareOnly` (the default:
  nobody is asked, nothing changes), `PreferHardware` (a layer that the accelerator does not
  support, or a call that fails, runs in software) and `RequireHardware` (such a layer is an
  error); `TrainingConfig::inference_accelerator` is the accelerator. `RuntimeStats` counts
  `accelerated_layers`, `accelerator_fallbacks` and `accelerator_errors`. Training stays in
  software under every policy: forward pass, backward pass and optimizer. New test
  `tests/test_accelerator.cpp` with an accelerator that calls the software kernel.
- **A backend for NNLite**, the small NPU of the PSOC Edge E84, in `platform/psoc_edge`
  (`nnlite_plan`, tested on the host by `tests/test_psoc_nnlite.cpp`; `nnlite_accelerator`, on
  Infineon's PDL driver `cy_nnlite.c`): int8 `Linear` layers and int8 `Conv2d` layers with one
  group or depthwise. The output scaling comes from the scales of the model, one multiplier per
  output channel; zero points other than 0 are handled; the float32 bias is converted to 32-bit
  accumulator units; a fused `ReLU` or `ReLU6` becomes the clamp of the output. The tensors of a
  layer are copied into a workspace in the SoCMEM, which the NPU reaches as a bus master.
- **Results of an accelerator are not the bits of the PC.** An output element of a layer that
  NNLite computed is at most one quantisation step away from the software's for the same input,
  and through a model the differences add up. `train_compare` and the single-process check of a
  cluster, which require identical bits, run with the accelerator off as before; both passed on
  the kit with this runtime (int8 MobileNetV1; the kit as node 1 of three).
- **Starter of the PSOC Edge E84 AI Kit**: the registers of NNLite are open to the firmware, its
  two bus masters are checked, and the handoff record says so (`BOARD_FEATURE_NNLITE`). A
  firmware that uses NNLite needs the starter of this version; every other firmware runs on the
  earlier one as before.
- **Measured on the kit** with the new comparison firmware
  (`boards/psoc-edge-e84-ai/nnlite/app_nnlite_compare.cpp`, CMake option
  `EDGEIST_BOARD_NNLITE_COMPARE`): the int8 MobileNetV1 of `train_compare` takes 8.0 ms per
  sample with NNLite and 19.2 ms in software, with all 12 `Linear` and `Conv2d` layers in the
  NPU; per layer on the same input 0.11 % of the output elements differ from the software, each
  by one step; the predicted class is the same for 64 of 64 samples.
- **Found on the hardware**: the NPU computed wrong values in single output channels of 95 of
  6000 random layers while the bias values lay behind the weights in memory (the backend now
  puts bias and multipliers in front of the weights: none of the 6000 is wrong, each element is
  the one a model of the NPU's arithmetic computes); and the NPU rounds an exact half upwards,
  not away from zero.
- New page [`doc/hardware_acceleration.md`](doc/hardware_acceleration.md); section "NNLite" in
  [`boards/psoc-edge-e84-ai/README.md`](boards/psoc-edge-e84-ai/README.md); `doc/roadmap.md`: U4
  and section 5.3 are done. `README.md`, the index of `doc/`, `doc/testing.md`,
  `doc/architecture.md` and the German handbook describe the accelerator. The host suite has
  99 tests (88 without training); the documents that named older numbers are corrected (the
  German handbook and quick start still said 62 and 70, the cross build for the Raspberry Pi
  registers 68 tests, not 62).

### Documentation review and roadmap (2026-11-24)

- **New [`doc/roadmap.md`](doc/roadmap.md)**: the open work of the tree, collected from the notes
  in the READMEs, the limits of the documentation pages, the plans and the issues of the
  repository; a proposal for adding boards with less work (one description file per board
  instead of tables in the tools); how this tree gets back into the Git repository, what
  becomes of the three branches that start before the refactoring to version 2, and how the
  earlier ModusToolbox work on the PSOC Edge (NNLite accelerator) can be taken over.
- **Run for the first time with PyTorch** (2.15, Python 3.13): `nmcm/tests` (305 tests, among
  them `test_frontend_torch.py`) and `examples/train_compare/tests` (111 tests, among them
  `test_torch.py`), all passing. The pages that said the PyTorch paths had never been executed
  say so now (`README.md`, `doc/testing.md`, `doc/exporter.md`, the German handbook).
- **Measured firmware sizes instead of a stand-in link**: `doc/memory_budget.md`,
  `doc/stm32h563zi.md` and `examples/train_compare/README.md` quoted flash and RAM of a link
  with clang and without the C library. They now hold the release builds of the
  NUCLEO-H563ZI with `arm-none-eabi-gcc` 14.2: 261,360 bytes of flash and 395,156 of RAM for
  the default application; 46,700 bytes more flash and about 7.9 KB more RAM than the stand-in
  link for every `train_compare` case.
- **Statements that no longer held**, corrected: `Mul` and MobileNetV3 "not supported", "the
  target has an FPU", a fused `HardSwish` refusing every training mode (`README.md`); 59 tests
  instead of 95, no LSTM and no mixed cluster on boards, the C library changing the last bit
  (verification table of `README.md`); "not run on hardware" (`doc/stm32h563zi.md`,
  `doc/testing.md`, `doc/convolution.md`, `doc/restore_plan.md`, `doc/next_version_plan.md`,
  whose section 8 is now marked as the state of 2026-11-19); "cluster not tested"
  (`boards/frdm-mcxn947`, `boards/nucleo-n657x0-q`, `boards/esp32-thing-plus`); twelve boards
  instead of thirteen (`doc/architecture.md`, the German handbook, quick start and porting
  guide); the missing platforms, examples and the lab bridge in the repository layout.
- **`boards/README.md`, "Adding a board"**: two more steps name the tables of the tools and the
  pages of the documentation a new board has to be entered in.
- **The tree is a Git repository again** (locally; nothing is pushed): the branch
  `feat/models-boards-cluster`, 24 commits on the branch of the restored features, with the
  repository's dot files (CI workflows, devcontainer, lint configuration) back in place.
  `.gitignore` is new: the old one hid every `*.json`, `*.hex` and `*.bin`, among them the lab
  files and the models of the examples.
- **Generated headers no longer land in the source directory.** A header with a WLAN password
  lay in `generated/` of the source root: Espressif's SDKs read a component's `CMakeLists.txt`
  once in script mode, where CMake's binary directory is the directory it was started in.
  `EdgeistFirmware.cmake` writes no header in that pass, and the top-level `CMakeLists.txt`
  refuses a build inside the source directory.
- **Infineon's libraries under its end user licence are fetched, not kept in the repository**:
  emUSB-Host, mtb-srf and wifi-resources come from Infineon's repositories through
  `boards/psoc-edge-e84-ai/tools/fetch_drivers.py`, every file checked against
  `drivers/fetched.sha256`; CMake names the script when they are missing. The generated HTML
  documentation of Infineon's libraries and the `.git` directories of five of them are no
  longer part of the tree.
- **CI**: `build.yml` builds the presets under their present names, runs the Python suites
  with PyTorch and builds the firmware of six Arm boards, in Debian 13; `lint.yml` compiles all
  Python of the repository. Not run on GitHub yet; the commands passed on a clean export of the
  branch (`doc/roadmap.md`, section 2.1).
- For a public repository: the MAC addresses of two foreign devices in a test and the name of
  a phone's hotspot in two documents are replaced.

### FRDM-MCXN947: the same MAC address in every firmware

- **`board_unique_id()` reads the chip's UUID again** (`boards/frdm-mcxn947/board/board.c`). It
  called the boot ROM's `FFR_GetUUID()` after `FLASH_Init()` alone, which leaves the FFR fields of
  the flash config at 0. The ROM then returned the first 16 bytes of the flash (the vector table of
  the running firmware) and reported success. So the MAC address, a hash of the UID, changed with
  every firmware whose `HardFault_Handler` sat elsewhere: `02:ed:00:00:94:01` with the default
  firmware, `02:ed:00:00:94:02` with a `train_compare` node (seen in the first mixed cluster run,
  2026-11-23). `FFR_Init()` now comes in between, and every status is checked. On the board the
  default, sensor and `train_compare` node firmware all announce `02:ed:00:00:94:03`. With the new
  MAC the default firmware got a new DHCP address (10.42.1.155 on 2026-11-23, before .25); cluster
  runs use the fixed addresses of the lab files.

### Lab bridge between Ethernet and WLAN: Olimex ESP32-POE-ISO

- **New `boards/esp32-poe-iso`**, not an Edgeist node: an ESP-IDF project for the Olimex
  ESP32-POE-ISO (Rev. D: ESP32-WROOM-32D, LAN8710A) that opens the WLAN access point
  `edgeist-lab` (WPA2, channel 6, up to 10 stations) and bridges it at layer 2 to its Ethernet
  port (lwIP's IEEE 802.1D bridge, `esp_netif_br_glue`). WLAN boards that join it get addresses
  of the lab network from its router and are in one network with the Ethernet boards and the PC,
  broadcasts included, as a mixed cluster needs. A stand-in until a WLAN router in access-point
  mode takes over the same SSID.
- **Libraries:** Espressif's `lan87xx` 1.1.0 PHY driver from the ESP Component Registry (since
  ESP-IDF 6.0 no longer part of it), kept in `boards/esp32-poe-iso/components/lan87xx` with its
  licence (Apache-2.0) after its checksums were verified, so the build needs no network.
- **The WLAN's SSID and password** come from `boards/esp32-poe-iso/bridge_credentials.cmake`,
  local to the machine like `wlan_credentials.cmake` (a generated random password); they end up
  only in a generated header of the build directory.
- **Ethernet at 10 Mbit/s:** the ESP32 gives the PHY its 50 MHz RMII clock from its APLL, which
  is unstable while the WLAN is active (Espressif erratum CLK-3.22; the board has no oscillator
  for the PHY). At 100 Mbit/s 38 % of the pings through the bridge were lost, and 8 % of those to
  the bridge itself; the TCP echo stalled (3 KiB/s or a reset). With the PHY advertising 10BASE-T
  only: no loss in two minutes of load, TCP echo 411 KiB/s to a WLAN board (an ESP32 on a home
  router: 143 KiB/s).
- **Announcement:** the bridge announces itself on UDP 7007 like the boards
  (`link=bridge wlan=edgeist-lab stations=<n>`); `net_discover.py` lists it, the dashboard shows
  it in a group of its own.
- **The WLAN boards moved to `edgeist-lab`:** `boards/common/wlan_credentials.cmake` names the
  bridge's WLAN; the phone hotspot's SSID and password are kept in
  `boards/common/wlan_credentials.hotspot.cmake` (ignored by git like it: `wlan_credentials.*.cmake`).
  Built and flashed again with their default firmware, the SparkFun Thing Plus, the LOLIN32, the
  PSOC Edge E84 AI Kit and the Sipeed M0S Dock got addresses of the lab network and answered from
  the PC on the Ethernet 20 of 20 pings (5 to 14 ms on average) and 50 of 50 UDP echoes. The D1
  Mini, the CodeCell C6 and the Heltec WiFi Kit 8 (not connected that day) join at their next
  build and flash; the Raspberry Pi with a new SD card image or `nmcli`.
- **`lab_mixed.json` in the lab network:** the fixed addresses 10.42.1.240 to .251 (the Ethernet
  boards with those of `lab_5boards.json`) and the gateway 10.42.1.254 instead of 192.168.178.201
  to .213 and .1, so a mixed cluster runs in the lab without `--subnet` (which still moves a lab
  file into another network). On 2026-11-23 nobody answered on .238 to .252; on 10.42.1.207,
  where `--subnet 10.42.1` had put the LOLIN32, another device did.
- **First cluster of Ethernet and WLAN boards** (2026-11-23): `cluster_test.py` with
  `lab_mixed.json`, the NUCLEO-H563ZI, NUCLEO-F767ZI and FRDM-MCXN947 on the switch and the PSOC
  Edge E84 AI Kit, SparkFun Thing Plus and LOLIN32 in `edgeist-lab`: MobileNetV1 (loss within
  4.8e-07 of the PC) and the LSTM (3.9e-06) PASS, every board with its default firmware again
  afterwards.
- **`cluster_test.py` checks an ESP board's MAC before it flashes it** (`"mac"` in the lab file,
  now on every ESP board of `lab_mixed.json`): the bridge and the Thing Plus both have a CH340
  without a serial number, so their shared `/dev/serial/by-id` name leads to the one plugged in
  last, and a run could have flashed the bridge. The script reads the chip's MAC with esptool and
  takes the port of the same USB kind that answers with the board's MAC (found by the control
  dashboard's session). Since the first mixed run it asks the board's `"usb_path"` first (a
  `/dev/serial/by-path` name: its USB socket; the Thing Plus's is in `lab_mixed.json`): esptool
  resets every chip it asks, and the search had restarted the bridge once. On the board only the
  Thing Plus was asked afterwards, and the bridge kept running.

### Sipeed M0S Dock: Bouffalo Lab BL616, RISC-V with FPU, Bouffalo's WLAN stack

- **New board `boards/sipeed-m0s-dock`** (BL616: one T-Head E907 core at 320 MHz with a
  single-precision FPU, 320 KiB OCRAM + 160 KiB WRAM, 4 MiB flash, WLAN 6; USB-C to the chip's own USB
  controller): the first board with a Bouffalo chip, written by hand without Bouffalo's build system,
  Kconfig or tools. Startup, linker script, boot header, clocks, FreeRTOS 10.6.2, flash and the parts
  of Bouffalo SDK 2.3.39 it compiles (`drivers/bouffalo_sdk`, origin and licences in the board's
  README). Run on the board: inference (0.8 ms) and retraining (2.9 ms per sample) of the default
  model, A/B checkpoints across resets, a power cycle and flashing (commit about 0.1 s),
  `train_compare` with MobileNetV1 (PASS against the PC), the WLAN of a phone hotspot with WPA3 (SAE).
- **Toolchain and presets:** `cmake/toolchains/riscv64-unknown-elf-gcc.cmake` (Bouffalo's GCC 14.3.0
  with Picolibc, `-march=rv32imafc_zicsr_zifencei -mabi=ilp32f -mtune=thead-c906 -mno-strict-align`,
  Release `-O2`), presets `sipeed-m0s-dock-debug` and `sipeed-m0s-dock-release`.
- **Speed, with the same result bits:** the kernels' `matvec` from 85.9 to 20.3 cycles per
  multiply-add, MNIST inference from 2.5 to 0.8 ms and retraining from 6.7 to 2.9 ms, MobileNetV1 in
  `train_compare` from 78.7 to 19.7 ms per sample (every output and parameter line of its log
  unchanged). GCC's default tuning for RISC-V copied every element the kernels read with a call of
  `memcpy()` (it takes misaligned accesses for slow; the E907 does them in hardware in the cached
  memory): `-mtune=thead-c906 -mno-strict-align` for the Edgeist code; Bouffalo's Picolibc moves a
  byte per loop pass: `startup/libc_string.c` moves words; Release `-O2` instead of `-Os`, with
  `-fno-builtin` for the vendor code as in Bouffalo's SDK. In the uncached memory (the WLAN's
  buffers) a misaligned access is a fault: the vendor and board C code keep `-mstrict-align` (built
  without, the firmware restarted at the first WLAN scan). Details in the board's README, "Speed".
- **The flash at 80 MHz** (`board/board_flash.c`, `board_flash_init()`, the first thing
  `board_init()` does, before the system clock): as Bouffalo's SDK does after the start
  (`board_set_flash_80m()`), the read timing is measured – the flash clock raised in 29 steps from
  27.8 to 125 MHz (the WLAN PLL's fractional divider moved between them), the boot header read with
  four lines at each step and its CRC-32 checked – and the flash clock set to 80 MHz, the controller
  sampling the data 1 or 1.5 clocks after the edge, with a delay on the data lines where needed (the
  lab's board: 1.5 clocks with two delay steps). All from RAM (`.tcm_code`, `.tcm_const`) with the
  interrupts off; `board_flash.c` without jump tables, switch tables and the compiler's calls of
  `memset()`/`memcpy()`. The boot ROM still reads the flash with two lines at 40 MHz as the boot
  header says; Bouffalo's flash driver had switched the firmware to quad I/O already, but at 40 MHz
  (the README said two lines: that was the ROM). Weights in the XIP flash from 97 to 57 cycles per
  multiply-add, MobileNetV1 in `train_compare` from 19.7 to 18.2 ms per sample (training 20.3 to
  18.4 ms), MNIST inference from 0.77–0.83 to 0.71–0.74 ms, with the same result bits; checkpoints
  across flashing and resets, flashing through the 1200-baud touch and the WLAN (TCP echo PASS in
  the phone hotspot) checked on the board. A cluster node pays 1,232 bytes of heap and 1,904 bytes
  of code for it: its budgets became 150,268 bytes of RAM and 1,960,072 bytes of flash (measured
  again with the node build, set in `cluster_test.py`; 1,959,992 since the C++ constructors run,
  1,959,016 and 150,220 since the firmware says why it started, below).
- **Console and flashing over the chip's own USB, without a key:** the firmware is a USB serial
  device (CherryUSB, CDC ACM); `tools/flash.py` opens and closes it at 1200 baud, the firmware erases
  its boot header and restarts into the boot ROM's download mode, and the script flashes through it
  (`bflb-mcu-tool`); `tools/console.py --reset` restarts it at 2400 baud. Only the closing at those
  speeds counts: Linux opens a port again with its last speed.
- **`platform/bl616`:** flash driver (XIP window from the boot header's image offset, sectors of
  4 KiB) and cycle timer; host test `test_bl616_flash_layout.cpp`.
- **Network backend `bouffalo`** (`edgeist_firmware_options(NETWORK bouffalo)`,
  `boards/common/network/bouffalo`): the WLAN station on Bouffalo's stack, started in the order of the
  SDK's own start-up records, its events queued for the service task; the services, the stream and
  the cluster transport `posix_tcp` of the ESP32 and Linux boards on lwIP's sockets.
  `posix/` gives the POSIX networking headers Picolibc lacks and replaces lwIP's function-like socket
  macros with functions (they took the members `send()`, `close()` of `posix_tcp`);
  `edgeist_net_posix.c` gives `read()`, `write()`, `close()`, `fcntl()` (with lwIP's `O_NONBLOCK`),
  `clock_gettime()` and `usleep()`.
- **Found on the board:** the WLAN manager printed the network's password on the console (the
  firmware links a copy of the closed library whose `printf()` hides it); WPA3 needed the chip's
  random generator as mbedTLS's entropy; the MAC software's DMA is switched on at link time; UDP
  answers were dropped until `sendto()` copies into lwIP's memory in the WRAM
  (`LWIP_TCPIP_FORCE_TX_COPY`). Details in `boards/sipeed-m0s-dock/README.md`.
- **C++ constructors run** (`startup/sipeed_m0s_dock.ld`): Picolibc's `__libc_init_array()` walks
  `__bothinit_array_start` to `__bothinit_array_end`, which the linker script did not define (it had
  newlib's names only): no constructor had run, among them, in a cluster node, the transport
  object's (its sockets 0 instead of −1, its virtual table pointer 0). Defined now as in Picolibc's
  `picolibc.ld`. libstdc++'s emergency pool for exceptions then took 12,828 bytes of heap before
  `main()`; `startup/syscalls.c` gives `getenv()` `GLIBCXX_TUNABLES=glibcxx.eh_pool.obj_count=0`
  (the firmware has no exceptions), and the heap stays untouched as before: a cluster node keeps its
  RAM budget of 150,268 bytes, its image grows by 80 bytes (flash budget by the same sum 1,959,992
  bytes, now in `cluster_test.py`). On the board: a test firmware (constructors of
  `.preinit_array`, priority 101, C and C++ ran, 146,325 cycles before `board_init()`), the default
  firmware (checkpoints across flashing and a restart, `edgeist-lab`, ping, TCP and UDP echo PASS).
- **Why the chip started, and fault reports that survive the restart** (`board/board.c`,
  `board_hal.h`, `usb_console.c`): after the banner a line `Reset: ...` (`power-on`,
  `software (USB 2400 baud: ...)`, `software (USB 1200 baud: flashed through the boot ROM, ...)`,
  `software (after a fault, its report below)`, `watchdog`, `brown-out`, `chip enable pin`) with the
  bits of the GLB's reset recorder and of the HBN domain's reset events, which `board_init()` reads
  and clears at every start. The software power-on reset the firmware restarts with records nothing
  in either, so `board_reset()` (now given the reason, `board_restart_t`) leaves a note in the last 16
  bytes of the HBN RAM, which keeps it through every reset but a power cycle, the boot ROM's download
  mode and flashing included. Fault reports kept in `.noinit` had never arrived after the restart:
  the data cache writes back, and the reset dropped the report still in it; the report is now
  written back at once and `board_reset()` writes the whole cache back. Bouffalo's
  `HBN_Clr_Reset_Event()` cleared the events only once (they clear on the rising edge of the bit it
  leaves set; a later restart then said `watchdog`): now 0, 1, 0. On the board: a power cycle, 2400
  and 1200 baud with the default firmware; deliberate exceptions, a misaligned load from the WRAM (an
  exception, whose report now arrives) and watchdog resets with test firmwares. A cluster node pays
  976 bytes of flash and 48 bytes of heap for it: budgets 1,959,016 and 150,220 bytes (measured with
  the node build, set in `cluster_test.py`). Details in the board's README, "Restarts and fault
  reports".
- **Ready for clusters (not yet run in one):** lwIP's TCP connections sized as on the lwIP boards
  (10, nodes + 3 above seven nodes; Bouffalo's lwipopts.h kept lwIP's 5); the WLAN's heap measured
  (at most 54,588 bytes), a `train_compare` node with WLAN builds, with 151,500 bytes for arena,
  trainable image and tables (152,252 before the `-O2` build; 150,268 with the flash at 80 MHz;
  150,220 since the firmware says why it started), up to 8 nodes.

### Control dashboard: configure tests, give them models, check every node's memory, run them

- **New `boards/common/tools/control_dashboard/`** (`control_dashboard.py`, `http://127.0.0.1:8091`;
  standard library and numpy, a page without external resources): a web page, apart from the
  showcase dashboard and in its look, on which tests are configured, checked and run. Models are given to the page (`model.hex` and `model_trainable.hex`, uploaded or
  taken from `build/`), their layers are assigned to the boards of the lab files (one controller,
  or several in the network; divided evenly, or as `cluster_test.py` divides them), and every
  change is checked: a node whose layers need more RAM for inference than its board has, or more
  with retraining (every layer, the last layer, from a layer on; SGD, momentum, Adam), or more
  flash, is an error with its numbers. A click on a board shows its total memory, the memory
  available for a node, for inference and for training (maximum, taken, available) with the file
  and line each number comes from. The boards not available now (not announced, not on USB) are
  folded away. Tests are saved, listed, loaded and deleted from a menu, as JSON files in
  `build/control_dashboard/tests` (`--data`). Boards of the same kind (two NUCLEO-H563ZI) are told
  apart by an optional `"mac"` in their lab entries (for an ESP board the base MAC of `esptool read-mac`,
  whose station or Ethernet MAC it announces) or by their static node address; without either
  none is guessed and the page asks *which one?* (the showcase dashboard gives both the newest
  announcement of their kind and loses the other). The only board of its kind is its newest
  announcement; an older one (from its node's static address after a run) is no second board. Lab
  files and the budgets of `cluster_test.py` that change while the page runs are read again. An ESP
  board with `"usb_path"` is on USB by its socket, and a tool on that port keeps runs off it.
- **Running a saved test** (`run_test.py`, started from the page or by hand): with the boards, the
  order and the split of the test, and the functions of `cluster_test.py` (imported, not
  changed): the train_compare case of the model (found in `build/` by the CRC-32 of its files)
  is copied and divided, the device program runs on the PC on one device and as a cluster and is
  compared with the PC reference, the firmware of every node is built; *Build only* stops there
  and touches no board. *Run on the boards* (after a confirmation) gives the coordinator its
  default firmware first, flashes the workers and the coordinator while its console is captured,
  compares the log and gives every board its default firmware back, also after an error or a
  stop. One run at a time, and none while another program uses the test's boards (a runner such
  as `cluster_test.py`, or OpenOCD, a flash or a console of one of them). The page shows the
  phase, every node with its arena and the memory of its linked firmware, the three results and
  the log. Built for four boards from the page (MobileNetV1 as `cluster_test.py` ran it on
  2026-11-23: the same arenas, the same memory use within a few bytes) and run from the page on
  the boards, MobileNetV1 each time, PASS on the boards (loss per step ±4.8e-7, as on the PC), every
  board back on its default firmware: the NUCLEO-H563ZI and the NUCLEO-F767ZI; all five Ethernet
  boards (the NUCLEO-N657X0-Q from RAM, the FRDM-MCXN947 through pyOCD, the MCBSTM32F200 through
  its ULINK-ME); the PSOC Edge E84 AI Kit on its own; later each of four boards alone for its speed,
  the Sipeed M0S Dock alone, and four Ethernet boards divided by time and evenly (below).
- **The numbers**: the boards' total RAM from the memory regions of their linker scripts (or the
  chip's memory in their README); what a node may use from `cluster_test.py` (`RAM_BUDGETS`,
  `PEER_RAM_BYTES`, `CASE_BUDGETS`, imported); what a node needs from the runtime itself: the new
  `edgeist-plan-model` (`plan_model.cpp`, built against `build/host-release` by
  `build_planner.sh`) calls `MemoryPlanner::estimate()` in inference and in the test's training
  mode and `Node::arena_bytes()`, and composes the arena as the train_compare firmware does.
- **Time per sample, and Fit by time** (`timing.py`): the time of a sample through the chain of
  nodes, compute and frames added as the protocol runs them one after the other (spreading a
  model divides its memory, not its time): the work of every layer (its multiply-accumulates, or
  its elements), the speed of every kind of board from a measured run of a whole model on it alone
  (the dashboard's own single-controller runs and runs stated in the repository), the frames from the
  measured round trips and TCP rates of the boards. The page shows the time of every node and of a
  sample; *Fit to the boards* can choose the division with the least time per sample that fits
  every board (`/api/divide` with `"how": "time"`). Checked on the boards with MobileNetV1: with the
  speeds of four boards run alone from the page (NUCLEO-H563ZI 23.0 ms per sample, NUCLEO-F767ZI
  20.4, NUCLEO-N657X0-Q 7.4, FRDM-MCXN947 38.2; later the Sipeed M0S Dock 19.7, and 18.2 with its flash
  at 80 MHz: the newest run of a board counts) and the PSOC's, the
  model gives 23.88 ms per sample for the run on the H563 and the F767, which took 23.13 (+3.2 %;
  with retraining +3.3 %), and 17.61 ms for the five Ethernet boards, which took 15.92 (+10.6 %;
  +12.7 %). Run afterwards on four Ethernet boards (H563, N657, MCXN, F767): *Fit by time*, the same
  division as by memory there, 12.37 ms per sample (the model 12.73); divided evenly 26.02 ms (the
  model 25.84). The checks warn when the boards of a cluster are in different IP networks now.
- **The Sipeed M0S Dock** is a board of the page (its memory from its linker script, its budgets
  from `cluster_test.py`): a run flashes it through `tools/flash.py`; on its own its train_compare
  firmware is built without WLAN and its log read from the console that comes back after the flash;
  as node 0 of a cluster it is an error of the checks (its console is gone while it is flashed).
  Run from the page on the board alone: MobileNetV1 PASS, 19.7 ms per sample (as built with -O2) and
  18.2 ms after its flash went to quad I/O at 80 MHz, its default firmware back afterwards; built as a
  worker behind the NUCLEO-H563ZI.
- **Checked against known cases** (`tests/`, 51 tests): the five-board MLP of `boards/README.md`
  (each worker's planned arena is its arena peak measured on the board plus the 32-byte alignment
  reserve of `Node::arena_bytes()`), nine `cluster_test.py` cases (the same plans as
  `edgeist-train-compare --plan-ranges` for every layer range; 43 measured host peaks within the
  plan; RAM, budgets and the chosen division of three runs as in their `partitions.json`), an
  inference and a retraining that do not fit the MCBSTM32F200, saving and loading through the
  HTTP API, and runs up to the host runs, what keeps a test from running and which programs keep
  a run off the boards. Checked in the browser, a build and a stop included.

### The same bits on every board: the runtime's own exp, log, log1p and tanh

- **New `edgeist/runtime/math.hpp`** (`runtime/src/math.cpp`): `exp`, `log`, `log1p` and `tanh` in
  float32 with the operations of IEEE 754 only, one at a time and without contraction, and
  `one_minus_power` for Adam's bias correction (`1 - beta^t`: the power by repeated squaring in
  float64, the difference rounded once). Softmax, Sigmoid, Tanh (and so the gates of LSTM and GRU),
  the losses and Adam use them instead of the C library's `expf`, `logf`, `log1pf`, `tanhf` and
  `powf`, whose last bits differ between C libraries: newlib's single-precision `expf` on a
  Cortex-M33 or Cortex-M3 and glibc's `expf` round differently in about one case in ten, so a
  cluster whose Softmax ran on an FRDM-MCXN947 did not compute the bits of one process on the PC
  (378 of 4,000 outputs of the showcase). On the boards the same day: the showcase with the
  FRDM-MCXN947, the NUCLEO-H563ZI or the NUCLEO-N657X0-Q as head, a chain of this PC, H563, F767
  and MCXN947, and the chain of five nodes with the N657 as head, all bit-identical to one
  process.
- **Accuracy** over every float32 argument (`doc/testing.md`, section 7): `exp` at most 0.537 ulp
  (0.05 % of the results not correctly rounded), `log` and `log1p` 0.840 ulp, `tanh` 0.816 ulp;
  `exp` with a table of 2^(j/32) as pairs of floats (256 bytes of flash), `tanh` above 0.55 with
  the rounding errors carried (Dekker's product). On a PC exp costs what glibc's does, log about
  1.7 times and tanh about 2.7 times as much. Without `EDGEIST_DETERMINISTIC_MATH` they are the C
  library's functions.
- **Results differ in their last bits** where these functions enter: the losses that a training
  reports (`log`), Adam's parameters (the bias correction), rarely a Softmax output.
  `tests/legacy_parity_changes.txt` lists 166 more results of the 2.0.0 recording (and 39 listed
  ones have new values); the legacy parity test now compares the numeric results on every
  platform, since they no longer depend on the C library. The Python simulations of
  `examples/train_compare` and `tools/golden_quant.py` form Adam's bias correction as the runtime
  does.
- **Tests**: `tests/test_math.cpp` (special values, the bounds on every 257th float, a digest of
  28,672 results that every platform must reproduce; GCC 14 and Clang 19 at `-O0` to
  `-O3 -march=native` give it, a build with contraction does not); `edgeist_math_exhaustive`
  checks every float32 argument.

### Showcase: train on the PC, retrain only the head on a board; a dashboard of the lab

- **New `examples/showcase`**: `prepare.py` trains a small convolutional network with PyTorch on
  the PC (scikit-learn's handwritten digits, scaled to 28 x 28; only the digits 0 to 5) and
  exports it with the backbone frozen in the model image and the head trainable;
  `run.py` divides it over a cluster (this PC as coordinator computing the frozen backbone, the
  board with the most RAM retraining the head with examples of all ten digits), builds and
  flashes the board, retrains and checks the result against one process. On the boards
  (NUCLEO-N657X0-Q as head): test accuracy 58.5 % -> 90.5 %, the unseen digits 6-9 0 % -> 85.7 %,
  bit-identical to one process. With `--all-boards` the NUCLEO-H563ZI, NUCLEO-F767ZI and
  FRDM-MCXN947 compute parts of the backbone (five nodes): the same accuracies, bit-identical,
  4,000 training samples in 58.4 s.
- **Address check before flashing**: new `boards/common/tools/net_addresses.py` (`check`, `free`)
  finds out who answers on an address without root rights (ping, then the kernel's neighbour
  table until the entry has settled, so devices that ignore pings count too) and tells the
  boards apart by the MAC addresses they announce. `cluster_test.py` and the showcase's `run.py`
  run it before they flash and stop on a conflict, naming free addresses (`--no-address-check`).
  The earlier `--all-boards` failures of the showcase (a frame from one board to the next never
  arrived) were such conflicts: the lab network's DHCP server had given .37, .39 and .40 of
  `lab_5boards.json` to other devices. The lab file now uses 10.42.1.240 to .244.
- **Transport trace**: `EDGEIST_BOARD_TRANSPORT_TRACE=ON` (`run.py --trace-transport`; off by
  default) makes the lwip_tcp transport print its connections, links, errors and first frames
  on the console.
- **Bit-identity with an M33 head**: with the NUCLEO-H563ZI or FRDM-MCXN947 as head the
  single-process check first found the last bits different (MCXN947: 378 of 4,000 outputs, at
  most 1.2e-7), at the same accuracies: their newlib's `expf` rounds otherwise than glibc's. Fixed
  by the runtime's own elementary functions (the section above); both are identical now.
- **New dashboard** `boards/common/tools/edgeist_dashboard.py` (standard library, one page
  without external resources, `http://127.0.0.1:8090`): the nodes in the network by Ethernet and
  WLAN (announcements), the boards on USB, this PC's interfaces, the model's layers under the
  node that computes them (inference or retraining), the training (phase, accuracy per class
  before and after, loss per epoch, timing, the single-process check), the status lines.
- **Frozen prefix on PC and boards**: `edgeist-distributed-host --frozen-prefix N` and
  `EDGEIST_BOARD_FROZEN_PREFIX` (default application) select `FrozenLayerTraining`, so that the
  nodes in front of layer N run no backward pass; the session handshake checks that all agree.
- **`edgeist-distributed-host`** prints the accuracy per class and, in its plan line, the node's
  frame buffers (`node buffers N bytes`, `Node::arena_bytes`), which a board's arena needs on top
  of the runtime's planned peak: `distribute_model.py` and the showcase add them (a worker of the
  showcase stopped with `scratch arena exhausted` without).
- **Old nodes stopped before a run**: a node loaded into RAM on the NUCLEO-N657X0-Q keeps running
  after a test; `n6_ram.cfg` has `n6_stop` (a reset into the boot ROM), which `cluster_test.py`
  uses as that board's "default firmware" and before flashing, as the showcase does.
- **WLAN**: the WLAN boards join the phone hotspot of the lab (`boards/common/wlan_credentials.cmake`,
  local); the PSOC Edge E84 AI Kit was flashed with it, the ESP default builds rebuilt.

### FRDM-MCXN947: temperature sensor and touch pad; a camera driver (not tested on the board)

- **Sensors for the sensor application** (`boards/frdm-mcxn947/board/sensors.c`, by hand on the
  register definitions of the device header): the board's P3T1755DP temperature sensor (0x48) on
  I3C1, used as I2C controller at 100 kHz (`board_i3c.c`; P1_11 drives the 1 kOhm pull-up of SDA),
  and the touch pad on TSI0 channel 3, self-capacitance with the defaults of NXP's TSI driver
  (`touch.c`; the channel is how far the counter falls below its baseline, which follows slow
  drift only). On the board: 25 Hz, both channels read in 952 us; temperature 20.5 to 25.8 C in
  steps of 0.0625 C; touch 0 untouched and 32 counts with a finger; `sensor_teach.py` `info`,
  `record` and `watch` over Ethernet.
- **Camera driver for an OV7675 module through the SmartDMA** (`board/camera.c`, `board/dvp.c`,
  `board/board_lpi2c.c`): NXP's SmartDMA camera firmware (`drivers/mcuxsdk/smartdma`, BSD-3-Clause)
  stores QVGA RGB565 frames in 16 parts; the interrupt places
  them in two frame buffers, converted to RGB as on the PSOC Edge E84 AI Kit. The camera header's
  D0-D3 share P1_4-P1_7 with the Ethernet's RMII lines, so the driver is written for NXP's wiring
  that keeps the Ethernet (wires to the test pads TP12, TP31, TP16, TP18; SJ16 and SJ26 moved). Not
  tested on the board: it was left unmodified. It builds, the camera application links (with a small
  test model), and without a camera it stops with a message (tested).
- **Common OV7675 driver**: `ov7675_set_pclk_reverse()` (COM10 bit 4, which Zephyr's settings for the
  SmartDMA leave clear); `ov7675_init()` is unchanged for the PSOC Edge E84 AI Kit.
- The default application gives the same numbers on the board as before (682 us inference and
  2687 us training per sample, commit 292 ms); the firmware grew by 248 bytes (the SmartDMA interrupt).

### PSOC Edge E84 AI Kit: the 16 MiB HyperRAM

- **The kit's 128-Mbit Octal xSPI HYPERRAM on SMIF1** works (`boards/psoc-edge-e84-ai/board/hyperram.c`,
  by hand on the PDL's SMIF driver): slave select 2 (P0.1), DQ0 to DQ7 on P4.0 to P4.7, 8D-8D-8D
  transfers (read EEh, write DEh, 4 address bytes, 15 cycles of latency: the values Infineon's QSPI
  Configurator gives the S70KS1283 of the PSOC Edge E84 Evaluation Kit), memory-mapped at
  0x64000000, 200 MHz. Found on the board: the memory takes writes only after a Write Enable
  (06h 06h), and its read data must be sampled with RWDS (with the SMIF's own clock the bytes of a
  cycle come out of order); merging transfers fails at the boundary of its two 8-MiB dies.
- **Tested at every start**: every setting of the read delay line on a test pattern (all 16 work),
  then every word of the 16 MiB with its own address and with the inverse (0.83 s); 80 MB/s write,
  81 MB/s read through the Cortex-M55's cache. Without a passing test (or with an older starter)
  the firmware runs as before, without it.
- **Starter**: clocks and enables SMIF1 (its MPCs initialise themselves only while the SMIF core is
  enabled), opens both MPCs of the HyperRAM and SMIF1's pads for the non-secure side; the handoff
  record (version 2) says whether the HyperRAM is open, and the firmware starts without it if not.
- **Heap over SoCMEM and HyperRAM** (`startup/syscalls.c`): a request goes to the rest of the
  SoCMEM while it fits, else to the HyperRAM; the linker script has a region `HYPERRAM` with
  `.hyperram` for buffers and the heap's second region. The default application is unchanged
  (inference 310 us, retraining 1236 us per sample, commit 1.08 s).
- **Camera application with the full MobileNetV3-Small** (the default model of every board: the
  classifier of 1000 classes trainable, 4.1 MB, arena 6.3 MB, both in the HyperRAM): 7.8 s per
  frame on the board, with frames of 320 x 240 and of 640 x 480 (`teach3`, arena 2.2 MB in the
  SoCMEM: 4.4 s). Trained on the board over the network: a class taught with
  `sensor_teach.py label`, the 4.1 MB image saved as a checkpoint in 34.0 s and loaded again after
  a reset. New option `EDGEIST_BOARD_CAMERA_TEST_PATTERN`: a moving test pattern instead of a camera.
- **Camera application on lwIP boards** (`boards/common/app/app_camera.cpp`): it now calls
  `edgeist_net_poll()` once per pass of its loop. Without it a board with lwIP (the PSOC) got no
  address and no commands in the camera application; with the sockets of Linux or ESP-IDF the call
  only yields. It formats probabilities and losses (console, replies, the stream's JSON) with
  integers now: newlib-nano, the C library of the bare-metal boards, prints no floating point, so
  they were empty there and the replies carried bytes of earlier ones.

### Every board in one cluster: Ethernet and WLAN in `cluster_test.py`

- **`examples/train_compare/cluster_test.py` builds and flashes every kind of board** of the
  repository, not only the five Ethernet boards: the PSOC Edge E84 AI Kit (`"flash": "psoc"`,
  KitProg3), the ESP32 boards (`esp-idf`, `tools/idf.sh`), the Heltec WiFi Kit 8 (`esp8266`,
  `tools/sdk.sh`) and the Raspberry Pi Zero W (`pi`: the node's program over SSH into
  `~/edgeist-cluster`, beside its default firmware; the Pi can also be the coordinator, its log
  followed over SSH). A board of the lab file names its directory (`board`; `preset` still
  works), `console` may be a pattern, and a board may give `gateway`, `netmask` and
  `default_build`.
- **New lab file `lab_mixed.json`**: all thirteen boards of the lab in one IP network
  (10.42.1.240 to .251 since the lab bridge, first 192.168.178.201 to .213; the Pi keeps its DHCP lease,
  `"ip": "auto"` asks it over SSH). `--subnet` moves the addresses of a lab file into another
  /24 network, `--gateway` sets the gateway, `--skip` leaves a board out.
- **Which boards take part** is decided per scenario: boards that cannot hold even the smallest
  part of the model, and boards beyond the number of parts of the model, are left out; when no
  division fits, displays (`monitor`) go first, then the smallest boards. The summary has a
  column *Ausgelassen*, `result.json` a `left_out` list; `--all-boards` makes leaving a board out
  an error. A board whose node does not link is left out and the division made again.
- **Default firmware back** after the last scenario on every board that ran a node (`--keep`:
  not); a board left out of a scenario that still runs an old node gets it at once.
- **Clusters of more than seven nodes on lwIP:** lwIP allowed ten TCP connections
  (`MEMP_NUM_TCP_PCB` in `boards/common/network/lwip/port/lwipopts.h`), and a node holds one to
  every other node; above seven nodes no connection was left for the echo service or a restarted
  peer, and from eleven on the cluster could not form. `EdgeistFirmware.cmake` now gives a node
  of a larger cluster nodes + 3 (164 bytes each); the value in `lwipopts.h` is only a default.
- **RAM budgets for the size of the cluster:** on lwIP every further node costs a node the
  receive window of the transport (5,840 bytes, 2,920 on the MCBSTM32F200) and a connection, so
  `cluster_test.py` takes a board's RAM budget as its budget alone minus that much per other
  node (five nodes give the budgets of 2026-11-20). Boards that cannot hold the connections of a
  cluster are left out: the Heltec WiFi Kit 8 above eight nodes (16 sockets in the ESP8266 RTOS
  SDK, up to seven of them for the node's own services); a lab file may set `max_nodes`.
  `--skip` takes a comma-separated list. The PSOC budgets include its HyperRAM driver.
- **No old coordinator for the new workers:** the coordinator's board gets its default firmware
  before the workers are flashed. A node gives up for good when a lower node answers its hello
  with another node count (`lwip_tcp`, `posix_tcp`), and after a power-on the NUCLEO-H563ZI still
  ran the coordinator of an earlier five-node cluster, which waited for its workers: all new
  workers stopped (found on 2026-11-23). With it, MobileNetV1 on four Ethernet boards with this
  script: PASS, loss within 4.8e-07 of the PC.
- **The Sipeed M0S Dock in the lab** (`m0s`, 10.42.1.251, `"flash": "bouffalo"`): `cluster_test.py`
  builds it with its CMake preset and flashes `<firmware>.flash.bin` through the chip's boot ROM over
  its own USB (`boards/sipeed-m0s-dock/tools/flash.py`, no key, no probe), its default firmware back
  the same way. Its budgets were measured on 2026-11-23 (the board's last build of that day: -O2,
  flash in quad I/O at 80 MHz, C++ constructors run, the reason of every start): 1,959,016 bytes of
  flash for a node, 150,220 bytes of RAM for a node alone (the OCRAM heap of a MobileNetV1 node with
  WLAN, less the 54,588 bytes its WLAN took at most on the board, less 4 KiB), 512 less per other
  node (a socket's mailbox and semaphore; its TCP windows are in the WRAM), 8 nodes at most (16
  sockets, up to eight for its services). It cannot be the coordinator (its console is the chip's own
  USB, gone while it is flashed): the lab check says so. Built as a worker behind the NUCLEO-H563ZI
  (MobileNetV1); a cluster with it and its static address have not run on the board yet.
- **One build directory per board** (`<work-dir>/builds/<name>`), built again incrementally for
  every scenario; the output of every build stays in the scenario's directory.
- **`train_compare/nodes.py`**: the flash and RAM of every layer range are computed once for all
  orders; with more than eight nodes `fitting_order()` searches the order of the boards (local
  search: swap two, move one, from three starting orders) instead of trying all of them (11! for
  twelve nodes); `best_worker_fill()` says whether a board can hold any part at all. Tests in
  `tests/test_nodes.py` (a twelve-node division, the search against all orders).

### PSOC Edge E84 AI Kit: Cortex-M55 with a secure Cortex-M33 starter, WLAN through Infineon's WHD, the kit's sensors

- **New board `boards/psoc-edge-e84-ai`** (Infineon PSE846GPS2DBZC4A: Cortex-M55 with Helium at
  400 MHz, Cortex-M33, 5 MiB SoCMEM, 64 MiB QSPI NOR flash, CYW55513 WLAN): configured by hand, no
  ModusToolbox configurator. A **starter** of its own (`starter/`, secure, Cortex-M33, its own CMake
  project with the MCUboot header the boot firmware expects) sets the clocks (path 0 from the kit's
  24 MHz oscillator to 400 MHz), the MPCs, PPCs, SAU and the DMA bus masters, and starts the
  Cortex-M55; the firmware runs non-secure from the SoCMEM on **FreeRTOS** (main() in a task).
  Checkpoints in the QSPI flash. Run on the board: inference, retraining, A/B checkpoints across
  resets and resets during a commit, `train_compare` with MobileNetV1 (PASS).
- **WLAN** through Infineon's WHD 5.3.1 on a HAL of the board's own (SDIO through the PDL's SD host
  driver) and the shared lwIP layer: DHCP, announcement with RSSI, ping, UDP and TCP echo. The WPA2
  key is computed at build time; the first join after a reset is retried at once (the router still
  holds the old, protected association).
- **The kit's sensors** as data source of the sensor application: 16 channels (BMI270, BMM350,
  DPS368, SHT4x, two PDM microphones, BGT60TR13C radar with a range profile per frame), with a
  model of their own (`examples/sensors/psoc_edge_e84_ai`). New common drivers in
  `boards/common/drivers`: `bmi270` (with Bosch's configuration file), `bmm350` (Bosch's
  BMM350_SensorAPI), `dps368`, `sht4x`, `bgt60trxx` (Infineon's driver core).
- **USB camera** (UVC on SEGGER's emUSB-Host for the chip, `usb/`): driver written; the camera does
  not enumerate yet (it does not answer its first control transfers), also with the USB PHY's
  reference straight from the 24 MHz oscillator (CLK_HF8 through clock path 4, as in Infineon's
  vision example). Analog microphones not yet.
- **DVP camera: the OV7675 module of the kit** at its camera connector (`board/dvp.c`,
  `board/camera.c`): XCLK from a TCPWM, each PCLK pulse a DataWire DMA transfer of port 16 into
  the frame buffer, HREF and VSYNC interrupts for lines and frames, QVGA RGB565 at about 5 frames
  per second, the register values of Infineon's `camera-dvp-ov7675` (Apache-2.0). The camera
  application takes the OV7675 if it answers, else the USB camera. New common driver
  `boards/common/drivers/ov7675`; `board_i2c.h` has the camera's bus (SCB5). Capture not tested
  yet: no module was connected.
- **Cluster node over WLAN:** the PSOC as node 1 of three with the PC, bit-identical to the PC alone.
- **Shared:** `edgeist_wlan_config()` moved to `EdgeistFirmware.cmake` (the ESP-IDF boards and the
  PSOC use it); `edgeist_firmware()` takes `CAMERA_SOURCES`; `edgeist_firmware_options()` takes a
  board's default models of the sensor and the camera application (`SENSOR_MODEL`,
  `CAMERA_MODEL`, with their trainable images); lwIP: `SYS_LIGHTWEIGHT_PROT` and software
  checksums (`EDGEIST_LWIP_SOFTWARE_CHECKSUMS`) selectable by the board; `edgeist_netif.h`:
  optional `board_netif_link()` and `board_netif_rssi()`, shown in the announcement.
- **Compiler: `-fno-branch-count-reg` for every Cortex-M55 build.** GCC 14.2 miscompiles
  low-overhead loops for `-mcpu=cortex-m55` (code after a loop tested the loop's flags instead of
  its condition; lwIP's checksum was wrong). The NUCLEO-N657X0-Q is built with it as well and
  should be run again on the board.

### Raspberry Pi Zero W: Linux as a board; the camera and torchvision's MobileNets; faster 1x1 and depthwise convolutions; the camera's frames on the network

- **New board `boards/raspberry-pi-zero-w`** (BCM2835, one ARM1176JZF-S core at 1 GHz, 512 MiB, WLAN,
  CSI camera; Raspberry Pi OS Lite 32-bit): the first **Linux board**. The firmware is a program of the
  system with the application, network services and cluster transport of the other boards. Run on the
  board: inference, retraining, A/B checkpoints, WLAN (DHCP, announcement, UDP and TCP echo, status
  lines), the camera application with the real camera, learning on the board across a restart.
  `tools/sd_image.py` prepares the SD card (cloud-init: user, WLAN of `wlan_credentials.cmake`, SSH key,
  host name; the password only as a SHA-512 crypt hash), `setup_pi.sh` the LED rule, `pi.sh`
  deploys, runs and installs the firmware as a systemd service, `sysroot.sh` copies the sysroot.
- **Linux platform** for every Linux board: `boards/common/drivers/linux_board` (clock, device ID from
  the device tree, status lines, the checkpoint file mapped read-only into the address space),
  `platform/linux` (`LinuxFlashDriver`: the file as NOR flash, found behind the mapping through
  `/proc/self/maps`, every erase and program written through with fdatasync; `CycleTimer` on the
  monotonic clock), `edgeist_linux_firmware()` in `EdgeistFirmware.cmake` (`NETWORK linux`), and the
  network layer on the kernel's sockets (`boards/common/network/linux`: interfaces, link from the
  operstate, address and how it came by netlink, signal strength; `edgeist_netif_linux.h` names the
  board's interfaces). A build for an operating system is a host build now, also a cross build for
  Linux: the tests, examples and transports are built for the board.
- **The socket services are shared** (`boards/common/network/sockets`): the service task
  (announcements, echo, status lines, commands) and the `posix_tcp` cluster transport moved out of
  `network/espressif`; ESP-IDF, the ESP8266 SDK and Linux implement the few operating-system calls of
  `edgeist_net_sockets.h` (FreeRTOS: `espressif/edgeist_net_os_freertos.c`, POSIX threads:
  `linux/edgeist_net_os_posix.c`). The announcement says `echo=0` when the echo port could not be
  opened (on Linux port 7 needs `CAP_NET_BIND_SERVICE`, which `pi.sh deploy` gives), and a board no
  longer shows its own status lines twice where the stack delivers its broadcast to itself. The D1
  Mini ran the refactored layer: WLAN, DHCP, announcement, UDP echo 100 of 100, TCP echo.
- **Cross build for the Raspberry Pi** (`cmake/toolchains/raspberry-pi-zero-w.cmake`, presets
  `raspberry-pi-zero-w-release`, `-debug`, `-camera`): clang and lld of the PC, the board's headers and
  libraries as sysroot, `-mcpu=arm1176jzf-s -mfpu=vfp -mfloat-abi=hard -marm -munaligned-access`.
  **The tests run on the board** (all 62 without a failure in 36 minutes, `edgeist_legacy_parity`
  skipped for the 32-bit data model): `boards/raspberry-pi-zero-w/tools/run_on_pi.sh` is CTest's emulator
  (copies of the sources and of the named build files on the board, paths and `EDGEIST_*` variables
  turned into theirs). The workflows that a script drives on the PC (train_compare flows, the
  distributed_host demos, the desktop smoke test) are not registered in a cross build. The tests wait
  for the Python golden model up to 900 s in a cross build (it takes about a minute on the Pi Zero W)
  and 120 s on the PC, instead of 60 s (`EDGEIST_PYTHON_TIMEOUT`, set in `tests/CMakeLists.txt`). 51
  warnings that only clang on a 32-bit target gave (sign and width conversions in tests and examples)
  are fixed.
- **The camera as a data source**: `edgeist_camera.h` (a board's camera, `camera_none.c` for the
  others), `boards/common/drivers/rpicam` (`rpicam-vid` as a child process that ends with the firmware,
  YUV 4:2:0 to RGB in the colour space libcamera reports: sYCC, SMPTE 170M or Rec. 709) and the camera
  application `boards/common/app/app_camera.cpp` (`EDGEIST_BOARD_APP=camera`): the newest frame, cut to
  the model's aspect ratio and scaled, classified whenever the model is ready; `info`, `watch`,
  `label <k>`, `save`, `forget`, `snapshot` over UDP (`sensor_teach.py`, which now waits for answers
  that take seconds and takes snapshots). Only the last layer is trained (`LastLayerTraining`).
- **The camera's frames on the network**: a stream in the network layer (`edgeist_net.h`:
  `edgeist_net_stream_open()`, `_clients()`, `_send()`; `boards/common/network/sockets/edgeist_net_stream.c`,
  a task of its own on the socket stacks, stubs on bare-metal lwIP and without network): a TCP port
  (`EDGEIST_BOARD_STREAM_PORT`, 7013) whose clients, up to four, all get the messages of the
  application; a client gets the newest message when it connects, and a slow one skips messages and
  holds up neither the others nor the application. The announcement names an open stream
  (`stream=camera:7013`; `net_discover.py` shows it). The camera application sends every classified
  frame as the model saw it (a line of JSON with the best classes, then 224 x 224 RGB pixels);
  `boards/common/tools/camera_stream.py` finds the board by its announcement and writes the frames as
  PNG files or shows them in a window. On the board: a frame after every classification over WLAN,
  also with a client that read nothing; a classification 1 % slower. The D1 Mini ESP32 ran the
  default application with the changed network layer as before (announcement, echo, status lines). A Linux board ignores `SIGPIPE`
  now (`linux_board_init()`): before, a client of the TCP echo that closed its end while the board sent
  to it could end the firmware (the stream and `posix_tcp` send with `MSG_NOSIGNAL`).
- **The camera in VLC**: `boards/common/tools/camera_vlc.py` receives the classified frames, draws each
  one larger with the three best classes, their probabilities as bars and the frame number, and serves
  them as MJPEG over HTTP (`vlc http://localhost:8090/camera.mjpg`, or a browser): a steady video of
  four pictures a second, a picture that says what it waits for, a new connection when the board
  restarts. `--pi --vlc` does all in one command: the camera application on the Pi (in
  `~/edgeist-camera`), the video and VLC, stopped again when VLC is closed (or on Ctrl-C, SIGTERM,
  SIGHUP); VLC gets the video at every address, also with a typo. Checked with VLC 3.0.24 (its `mjpeg`
  demuxer) on the frames of the Raspberry Pi.
- **One model over every node that is there**: `boards/common/tools/distribute_model.py` finds the
  nodes (this PC as coordinator, the ESP boards that announce themselves and hang on USB, found by
  MAC, the Raspberry Pi over SSH), makes an MLP with a layer for every node, runs the cluster once on
  the PC to check the split and measure the arenas (a board whose part does not fit is left out),
  builds and flashes one firmware per board, trains with `--verify` and puts the default firmware
  back. On the board: PC, D1 Mini ESP32 and Raspberry Pi Zero W, 10 epochs over WLAN, checkpoint on
  all three, identical to one process (the first cluster with the Pi).
- **The shared network layer on the ESP8266**: the Heltec WiFi Kit 8 ran with it on 2026-11-22
  (announcement, UDP and TCP echo up to 1 MB, status lines on its display); its service task used at
  most 2 656 of its 3 584 bytes of stack.
- **Images as model input** (`runtime/include/edgeist/runtime/image.hpp`): `center_crop_resize()`,
  bilinear in 16.16 fixed point and integers only, so the PC, the boards and the Python reference of
  `make_models.py` see the same bytes; `pixels_to_float()`.
- **torchvision's weight files without PyTorch** (`nmcm_common.frontends.torch_pickle`,
  `.torchvision`): both formats of `torch.save`, read by an unpickler that knows only the names of a
  state_dict of tensors and runs nothing else; `mobilenet_v2` and `mobilenet_v3_small` written out as
  graphs, every tensor of the file checked against the architecture. `examples/camera/make_models.py`
  writes the camera models (pixels in, the ImageNet normalisation folded into the first convolution,
  a Softmax at the end, only the classifier trainable): float32, float16, int8 (MobileNetV2: the best
  class as float32 for 13 of 15 test photos; V3-Small's int8 is refused by the export check), and with
  `--teach K` a new classifier of K classes. `examples/camera/classify.cpp` (`edgeist-classify`) runs
  them on images and times them, also per kind of layer (`ModelRuntime::set_layer_observer()`, new).
- **Faster convolutions, the same bits**: the 1x1 path forms eight neighbouring elements of a row and
  two output channels of a group at once (`run_tile()`, `run_tile_pair()`), the depthwise path eight
  interior elements of a row; every element keeps its order of summation. On the Raspberry Pi Zero W
  MobileNetV2 takes 7.6 s per image instead of 21.6 s, MobileNetV3-Small 1.3 s instead of 2.9 s; on the
  PC 158 instead of 200 ms. The outputs of all five camera models are the same bits on the PC and on
  the board for all 15 test photos and for a camera frame.
- **Tests:** `edgeist_image_tests` (the bytes of the Python reference), `edgeist_linux_flash_tests` (NOR
  semantics of the file, a checkpoint across a restart), `edgeist_rpicam_tests` (the camera driver with
  a stand-in for `rpicam-vid` in all three colour spaces, timeouts, the end of the camera program), and
  `nmcm/tests/test_torchvision.py` (both file formats, a pickle that would run a command is refused and
  does not run it, the graphs against the names and shapes of torchvision's files), and
  `edgeist_net_stream_tests` (the stream over the loopback interface: the newest message on connect,
  a slow client that skips and holds up nobody, a fifth client turned away, `camera_stream.py` writing
  the pixels unchanged into PNG files): 93 tests in `host-debug`.
- **Tests on a 32-bit board**: three tests compared with numbers of x86-64. `edgeist_graph_tests`
  pins the arena use also for `alignof(std::max_align_t)` of 8 (32-bit Arm pads byte buffers less);
  `edgeist_legacy_parity` knows the data model of its recording (`platform.layout`, size_t and
  alignment) and on another one leaves out the results of damaged files (a 32-bit size_t turns some
  down earlier, with `OutOfBounds`) and the arena use (exit status 77); `edgeist_exporter_crosscheck_tests`
  finds its cases through `EDGEIST_EXPORTER_CASE_DIR` of the environment, which the emulator copies to
  the board.

### D1 Mini ESP32; the kernels on both cores of an ESP32; no check per element

- **New board `boards/d1-mini-esp32`** (ESP32-D0WDQ6 of revision v1.0 in an ESP32-WROOM-32, 4 MiB
  flash, CP2104, one LED on GPIO 2, D1 Mini size): the fourth ESP-IDF board, on the firmware,
  network layer and transport of the LOLIN32, whose flash layout and LED patterns it shares. Run on
  the board: inference, retraining, checkpoints, WLAN (DHCP, announcement, ping, UDP and TCP echo,
  status lines), and clusters with the PC over WLAN, as worker bit-identical to the PC with the
  kernels on two cores, and as coordinator with the PC's losses. One coordinator run of six stopped
  at the commit (`Timeout`: the coordinator waits 2 s per answer, and the board's flash writes halt
  its WLAN core during a commit over a weak signal), with one core for the kernels as with two.
  Unlike the LOLIN32 it starts at once after every reset.
- **`parallel_for()`** (`runtime/include/edgeist/runtime/parallel.hpp`, `src/parallel.cpp`): a loop
  whose work falls into independent items hands them to an executor that a board with a second core
  installs (`set_parallel_executor()`); without one, the default and the case of every board with one
  core, the body runs once for all items as before. Users: the rows of `matvec` and
  `rank1_accumulate` and the columns of `matvec_transposed` (Linear, LSTM, GRU, forward and backward),
  the rows of the int8 `Linear`, the output channels of the `Conv2d` forward pass, and the parameters
  of the optimizer step (`ModelRuntime` and `apply_sgd()`, `apply_momentum()`, `apply_adam()`). Each
  item is formed by one core with the operations of the loop in their order: the results are the
  same bits on one core and on two. The backward pass of `Conv2d` stays on one core (its input
  gradient takes the contributions of all output channels in channel order).
  `parallel_split.hpp` (`TwoThreadSplit`) is the part of a two-thread executor that is the same
  everywhere: chunks from an atomic counter, and a handshake by which the caller waits only for a
  helper that took part.
- **The second core of an ESP32** (`platform/esp32/second_core.hpp`, `SecondCoreExecutor`): a helper
  task on the core of the WLAN driver and the network, below their priorities, started by the
  firmware before the application on every ESP32 with two cores (`Kernels: on 2 cores`; the Thing
  Plus and the LOLIN32 as well, built but not run there). `-D EDGEIST_BOARD_KERNEL_CORES=1` leaves
  it out. On the D1 Mini: the matrix product of MNIST (`matvec` 10 x 784) 694 us on one core,
  362 us on two; a hand-over to the helper costs about 5 500 cycles (23 us), so loops split from
  2 048 multiply-adds on. MNIST inference 0.98 ms on one core, 0.70 ms on two; training 2.94 and
  2.0 ms per sample; a small CNN (`examples/mnist_tiny/make_model.py --conv`, new) 10.8 and 6.4 ms
  per inference, 27.2 and 22.7 ms per training sample.
- **No check per element** in `encode_float_span()`, `decode_to_float_span()` and the optimizer step
  of `ModelRuntime` (`apply_typed_optimizer()`): they went through `write_typed_value()` /
  `read_typed_value()` for every element, each checking the whole tensor view again, which on an
  ESP32 cost more than the matrix product of a layer. They check the view once and then write and
  read every element as those functions do (the optimizer through the codecs of the kernels): the
  same bytes. On the D1 Mini, one core: MNIST inference 1.53 to 0.98 ms, training 5.5 to 2.94 ms per
  sample; on the PC the training step of that model went from 297 to 23 us. Every board has this.
- **Tests:** `edgeist_parallel_tests` (which loops are split, every item exactly once, the two-thread
  protocol under load and with a helper that wakes up late, a `parallel_for()` inside a body, the
  same bits with and without an executor); the kernel, layer, quantisation, recurrent, optimizer and
  training tests run twice more with an executor (`tests/test_executor.cpp`,
  `EDGEIST_TEST_EXECUTOR=reversed|threads`): 89 tests in `host-debug`. A wrong split (columns of
  `matvec_transposed` by row) passes on one core and fails with the reversed chunks; ThreadSanitizer
  finds nothing in the two-thread runs.

### Wemos LOLIN32; float access of the kernels on Xtensa

- **New board `boards/wemos-lolin32`** (ESP32-D0WDQ6 of revision v1.0 in an ESP32-WROOM-32, 4 MiB
  flash, CP2104, one LED on GPIO 5): the third ESP-IDF board, on the firmware, network layer and
  transport of the Thing Plus. Run on the board: inference, retraining, checkpoints across resets,
  WLAN (DHCP, announcement, ping, UDP and TCP echo, status lines), and clusters with the PC over WLAN
  as worker and as coordinator, bit-identical to the PC alone. The one LED shows the state by a
  pattern (fast blinking: error; slow: no network; lit: done). After every reset by the EN line the
  ROM loader of this board fails once to read the flash and its watchdog restarts it (also with the
  firmware it came with): the start line then says `started after watchdog`.
- **Faster kernels on the ESP32, aligned float access on Xtensa:** ESP-IDF compiles with
  `-fno-builtin-memcpy`, so the four-byte copy with which the kernels load and store each float was a
  call into the C library. The element copies of the codecs (`runtime/src/layers/typed_access.hpp`),
  of `read_typed_value()` and `write_typed_value()` (`numeric.cpp`), of the int8 weight scales
  (`layers/common.hpp`) and of `float_bits.hpp` now use `__builtin_memcpy`, which the compiler
  expands inline all the same; on Xtensa the float codec loads and stores an aligned element with one
  32-bit access (`EDGEIST_ALIGNED_FLOAT_ACCESS`, on for `__XTENSA__`). The add layer uses the
  codecs. No call is left in the element loops of the kernels. On the LOLIN32: MNIST inference
  1.56 instead of 4.21 ms, training 5.6 instead of 11.3 ms per sample; the results are the same bits
  (cluster runs against the PC). The ESP8266's RTOS SDK compiles without `-fno-builtin-memcpy`: its
  copies were inline before, only the 32-bit access is new there (not measured). The host tests
  build the runtime a second time with the aligned path and run the kernel tests through it
  (`*_aligned_floats`, 74 tests in all).

### Heltec WiFi Kit 8: ESP8266 on its RTOS SDK, OLED as status display

- **New board `boards/heltec-wifi-kit-8`** (HTIT-W8266: ESP8266EX, one Xtensa L106 core at 160 MHz
  without FPU, 80 KiB of data RAM, 4 MiB flash, WLAN, CP2104 USB-UART, 0.91" OLED): the first board
  on the ESP8266 RTOS SDK v3.4 (the build system of ESP-IDF v4.0, GCC 8.4). Run on the board:
  inference, retraining and A/B checkpoints across resets with the small model of
  `examples/mnist_tiny`; WLAN with DHCP, announcement, ping, UDP and TCP echo; status lines; a
  cluster with the PC over WLAN as worker, bit-identical to the PC alone.
- **OLED as status display**, as on the MCBSTM32F200: a header with the board's address and a log of
  the status lines of the network (`board/display.c`), on the new common driver
  `boards/common/drivers/ssd1306` (SSD1306 on an I2C device, rows of text in the 5x8 font of X11
  misc-fixed with the Latin-1 characters, `make_font5x8.py`). The optional board function
  `board_status_address()` in `edgeist_board.h` gets the address of the primary interface from
  both network variants (lwIP and Espressif); every board without a display ignores it.
- **The runtime builds with GCC 8:** `Span` restricts its constructors by SFINAE instead of
  requires-clauses, `model_format.cpp` detects the optional header fields with traits, and the new
  `runtime/include/edgeist/runtime/float_bits.hpp` replaces `std::bit_cast` and `std::endian` in
  `protocol.cpp` (and the copy in `numeric.cpp`). No change for the other compilers; the host tests
  pass unchanged.
- **Network layer for both Espressif SDKs:** what ESP-IDF and the ESP8266 RTOS SDK share moved to
  `boards/common/network/espressif/` (WLAN station, service task with announcements, echo, status
  lines and commands, the `posix_tcp` cluster transport); `espidf/` keeps the interfaces on
  `esp_netif` and Ethernet, the new `esp8266/` puts the station on `tcpip_adapter` and adds the
  `poll()` the SDK lacks. The WLAN hooks of a board are in `edgeist_netif_wlan.h`
  (`edgeist_netif_espidf.h` includes it). Retested on the CodeCell C6: echo, commands and status
  lines of the sensor application.
- **Shared build for both SDKs:** `edgeist_espidf_firmware()` recognises the ESP8266 and selects
  backend, platform and SDK components; `NETWORK esp8266` in `edgeist_firmware_options()`; new
  options `MODEL`/`TRAINABLE` (a board's default model) and `APP_STACK_BYTES`. On the ESP8266 the
  libraries are compiled as `gnu++2a` and without thread-safe statics (the SDK's `pthread_once()`
  does not call its routine, so libstdc++'s guard of a function-local static threw). New
  `boards/common/tools/esp8266_sdk.sh` (CMake and Ninja with the SDK, flashed with ESP-IDF's
  esptool; the SDK's `idf.py` refuses current Python packages), `platform/esp8266` (cycle counter,
  checkpoint flash through `spi_flash`), `boards/common/drivers/esp8266_board`.
- **`examples/mnist_tiny`:** an MNIST model of 2 000 bytes (`AdaptiveAvgPool2d(7)`,
  `Linear(49 -> 10)`) for the samples of the default application; `make_model.py --hidden N` makes a
  six-layer variant to split over a cluster.
- **Data RAM on the ESP8266:** the network stack's packet buffers come from the data RAM that is
  left. With 2.2 KB left a TCP stream stalled; the board now keeps 11.9 KB (arena 18 KiB,
  application stack 6 KiB, service task 3.5 KiB, TCP window of two segments). The firmware on
  Espressif's SDKs prints the free heap when the application starts (on the ESP8266: how much of
  it is data RAM) and how much of its stack the application used.
- `esp_console.py` writes its log line by line, so the log can be followed while it runs.

### Sensors as a data source (CodeCell C6)

- **Board interface `edgeist_sensors.h`:** the channels of a board's sensors (name, unit, typical
  magnitude) and their newest values; `boards/common/firmware/sensors_none.c` for boards without
  (bare metal: `edgeist_firmware(... SENSOR_SOURCES ...)` replaces it).
- **Sensor drivers** in `boards/common/drivers` on an I2C device of three functions
  (`sensor_i2c.h`): `bno085` (a minimal SH-2/SHTP client: power-on packets, product ID,
  accelerometer and calibrated gyroscope, switched on again after a reset of the chip) and
  `vcnl4040` (ambient light, proximity). The CodeCell C6 lists 8 channels (`board/sensors.c`).
- **Sensor application** (`EDGEIST_BOARD_APP=sensors`, `boards/common/app/app_sensors.cpp`,
  `examples/sensors/`): samples all channels at `EDGEIST_BOARD_SENSOR_RATE_HZ`, runs the model on
  windows of `inputs / channels` samples, and trains it on the board with the class given over the
  network (`label <k>`), keeps it as a checkpoint (`save`), streams samples (`record`).
  `boards/common/tools/sensor_teach.py` drives it. Run on the CodeCell C6: 8 channels in 1.0 ms at
  25.0 Hz, a window in 3.5 ms, a taught class saved and loaded again after a reset.
- **Commands in the network layer:** `edgeist_net_command()` and `edgeist_net_reply()`
  (`EDGEIST_BOARD_COMMAND_PORT`, 7012), for lwIP and ESP-IDF.
- **Runtime contract tested:** an inference between the `train_sample()` calls of a micro batch
  changes neither gradients nor step nor weights (`test_inference_inside_a_micro_batch_changes_nothing`).
- **Fixes:** `esp_console.py` opened the port with DTR and RTS released, which passes through the
  reset signal of the ESP32-C6's USB-Serial/JTAG unit: opening the console reset the board; it now
  opens with both asserted. `test_restart_during_connect` of `posix_tcp` failed now and then (node 2
  could complete node 0 with the stale stream before the restarted node 1 came); node 2 now joins
  once node 0 has replaced the stream.
- **Ethernet and WLAN mixed:** the PC on the router's Ethernet and the ESP32-C6 on its WLAN ran the
  cluster test bit-identical to the PC alone.

### Microbots CodeCell C6: ESP32-C6, RISC-V without FPU

- **New board `boards/codecell-c6`** (ESP32-C6FH8: one RISC-V core at 160 MHz without FPU, 512 KiB
  SRAM, 8 MiB flash, WLAN 6, USB-Serial/JTAG): the second ESP-IDF board, on the same firmware,
  network layer and transport as the ESP32. Run on the board: inference (5.4 ms), retraining
  (18.1 ms per sample, software floating point), checkpoints across resets, WLAN, and clusters with
  PCs over WLAN as worker and as coordinator, bit-identical to the PC alone.
- **Edgeist on RISC-V and one core:** `platform/esp32` serves the RISC-V chip unchanged (cycle
  counter through `esp_cpu_get_cycle_count()`, flash through `esp_flash`); `app_main()` runs the
  application on core 0 of a chip with one core; the board's sdkconfig turns the idle-task check of
  the task watchdog off (the application computes for seconds while the network preempts it).
- **WLAN transmit power per board:** `board_wlan_max_tx_power_dbm()` in `edgeist_netif_espidf.h`.
  The CodeCell C6 takes 13 dBm: at full power the brownout detector reset it on the laptop's USB
  port, and a crash right after it hit a corrupted heap block; 14 starts with the limit were clean.
  Every ESP-IDF firmware prints why the chip started (`Board: ..., started after ...`).
- **Shared ESP-IDF board parts:** `boards/common/drivers/espidf_board` (clock, device ID, storage
  partition, status lines), `boards/common/drivers/ws2812_rmt` (the RGB LED of both boards, RMT
  memory per chip), `boards/common/tools/esp_idf.sh` and `esp_console.py` (each board keeps
  `tools/idf.sh` and `tools/console.py` as wrappers; the console opens the port with DTR and RTS
  released and reopens it after a reset), one local `boards/common/wlan_credentials.cmake` for all
  ESP-IDF boards (a board's own file still wins). `esp_idf.sh` puts a compiler that was installed
  without `install.sh` (`idf_tools.py install riscv32-esp-elf`) on the `PATH`.

### Abstract network layer; WLAN; SparkFun Thing Plus ESP32

- **Abstract network layer** (`boards/common/include/edgeist_net.h`, `doc/networking.md`):
  the firmware sees interfaces instead of one Ethernet port. `edgeist_net_interface_count()`
  and `edgeist_net_interface()` report each interface (name, medium Ethernet or WLAN, link,
  address, MAC, how the address came, WLAN signal); the first one is the primary interface
  and carries the node's address. The C++ half, `edgeist_net_cluster.hpp`, hands the
  application the cluster transport of the board's IP stack
  (`edgeist::net::cluster_transport()`): `app_default.cpp` and `app_train_compare.cpp` no
  longer name lwIP, `LwipTcpTransport` or `TCP_WND`. The announcement carries `link=` (and
  `rssi=` on WLAN); `net_discover.py` shows it.
- **ESP-IDF network layer** (`boards/common/network/espidf/`): `edgeist_net.h` on ESP-IDF's
  lwIP and `esp_netif` for a WLAN station and/or Ethernet (`edgeist_netif_espidf.h`: the board
  says which), both at once if a board has both; DHCP or static address, WLAN reconnection,
  announcement, echo and status lines from a service task, WLAN power saving off. The WLAN
  comes from the build (`EDGEIST_BOARD_WLAN_SSID`, `EDGEIST_BOARD_WLAN_PASSWORD`, best from a
  local `wlan_credentials.cmake` that is not part of the sources).
- **New board `boards/esp32-thing-plus`** (SparkFun Thing Plus - ESP32 WROOM, USB-C): an
  ESP-IDF v6.1 project with the components `board` (hardware) and `main`
  (`edgeist_espidf_firmware()` of `boards/common/cmake/EdgeistEspIdf.cmake`); `app_main()`
  (`boards/common/firmware/main_espidf.c`) runs the application in a task on the second core.
  `platform/esp32`: `CycleTimer` on CCOUNT and `esp_timer`, `Esp32FlashDriver` for checkpoints
  in a flash partition. `tools/idf.sh` (build, flash) and `tools/console.py` (console over USB
  with a log). Run on the board: inference, retraining, checkpoints across resets, WLAN, and
  clusters with PCs over WLAN, as worker and as coordinator, bit-identical to the PC alone.
- **Board interface:** `board_storage_region()` gives the checkpoint region (the linker
  script's on the bare-metal boards, `boards/common/firmware/storage_region.c`; a partition on
  the ESP32) instead of linker symbols in the application. `assets.S` assembles for Xtensa too.
- **`posix_tcp`**: runs on ESP-IDF's sockets (`<sys/poll.h>`, no `poll()` as a sleep);
  `edgeist_add_posix_tcp_transport()` builds it against another socket library. TCP keepalive
  on every stream as in `lwip_tcp` (`PosixTcpOptions::keepalive_*`, 5 s / 2 s / 4 probes). A
  node that restarts while the listener still waits replaces its old stream instead of being
  refused as a duplicate (`test_restart_during_connect`, as for `lwip_tcp`).
- **Build**: `EdgeistFirmware.cmake` works from another project (`EDGEIST_ROOT_DIR`, the
  version is read from the root `CMakeLists.txt`, `NETWORK espidf` without a linker script);
  `EDGEIST_BUILD_W5500_TRANSPORT` leaves the WIZnet library out (its `socket()` clashes with
  lwIP's); the runtime's install rules are skipped inside ESP-IDF. The five bare-metal
  firmwares build without warnings (stand-alone and as cluster node); host tests 70 of 70.

### Partition images: every node holds the parameters of its own layers

- **Model format** (`doc/file_format.md`, sections 3.2 and 3.3): the `reserved` field of
  the layout-3 model header is now `flags`; bit 0 marks a *partition image*, the image of
  one node of a cluster, with a 32-byte partition descriptor behind the offset table (layer
  range, size and CRC-32 of the complete images, the window of the trainable image). It
  holds the parameter blocks of its own layers and the headers and predecessor tables of
  all layers; its trainable image is the window of its layers in the complete trainable
  image, and the windows of a partition table form the complete image. Readers written
  before turn a partition image down (`flags` was required to be 0).
- **Runtime**: `ModelView::validate` reads partition images (`ModelInfo::partition_image`,
  `holds_parameters()`); `resolve_partition`, `MemoryPlanner::estimate` and
  `ModelRuntime::init` execute exactly the image's own layers and turn every other range
  down with `InvalidArgument`; `describe_partition` resolves the ranges of other nodes;
  `trainable_window`; `write_partition_image` and `complete_model_fingerprint`
  (`partition_image.hpp`). Parameter access of the owned layers is unchanged apart from the
  offset of the window.
- **Distributed**: nodes compare the fingerprint of the complete model, so complete images
  and partition images can be mixed; `ReadTrainable`/`WriteTrainable` offsets stay offsets in
  the complete image and a node answers for its own window; `Coordinator::read_trainable()`
  reads a range from the node that trains it; `commit()` syncs only on a coordinator with the
  complete image, otherwise every node commits what it holds; `sync_full_image` is refused
  for a partition image (`Node::init`, and a worker refuses session flag bit 9).
  `CheckpointManager` accepts an empty trainable image (generations with 0-byte payloads),
  so a node that trains nothing takes part in the two-phase commit.
- **Exporter**: `write_partition`, `split_model`, `join_partitions` (lossless round trip),
  `read_model` and `tools/validate_model.py` read partition images (the latter also against
  the complete images); 25 new format cases on which the three readers agree.
- **train_compare**: `split_case.py` writes the partition images of a cluster (even, given
  split, or the division in which the fullest node is least full in flash and RAM);
  `edgeist-train-compare --node-images`, `--write-node-images`, `--plan-ranges`; with
  `--nodes` every in-process node holds its partition image; the coordinator logs the
  complete model and streams the trained parameters of the others; the firmware of a cluster
  node embeds `<case>/nodes/node<k>`; `cluster_test.py` orders the boards and divides by the
  budgets of the lab file, `--build-only`, `--work-dir`, scenario `partitioned`. A
  MobileNetV3-Small of width 0.5 (1.59 MB of fp32 parameters, more than any board of the
  lab holds) trains bit-identically to one device on five in-process nodes and on the five
  boards of the lab, each holding the partition image of its layers (PASS against the PC,
  2026-11-20).
- **Tests**: `edgeist_partition_image_tests` (cutting every partition of seven models,
  broken images, runtime and cluster bit for bit, commit, reboot, handshake);
  `nmcm/tests/test_partition.py`; `examples/train_compare/tests/test_nodes.py`; the
  5-node flows compare the C++ and the Python cut byte for byte.

### Mul and MobileNetV3-Small

- **`Mul` layers are executed and trained** (layer id 18, until now reserved): the
  element-wise product of two tensors, the second with the same element count or one value
  per channel (the squeeze-and-excitation of MobileNetV3), with an optional fused
  activation. Kernel `layers/mul_layer.hpp`; the backward pass gives each input the output
  gradient times the other input (summed over a channel for a per-channel scale) and saves
  both inputs in the training forward (`plan_graph`). `pending_features.hpp` has nothing
  left to reject. Golden networks with `Mul` in `tools/golden_graph.py` (checked with finite
  differences) and in `tests/test_graph.cpp`: inference in fp32, fp16 and int8, training
  with SGD and Adam, every valid cut.
- **Exporter**: `Graph.mul()`, shape rules (same shape, or `(C,)`, `(C, 1)`, `(C, 1, 1)` for a
  first input of `C` channels), reference and int8 executors, writer and reader; the trace
  and `torch.fx` front ends turn `a * b`, `torch.mul`, `Tensor.mul` and `*=` into `Mul` and
  put the full tensor first (torchvision writes `scale * x`).
- **A fused HardSwish only blocks training where the gradient has to pass it.** `init`
  checks the layers that the planned backward pass runs through (`plan_backward`) instead of
  the whole partition, so the classifier of a MobileNetV3-Small behind fused HardSwish
  layers can be retrained.
- **`examples/train_compare --variant v3`**: MobileNetV3-Small (the eleven bneck blocks of
  torchvision's `mobilenet_v3_small`, squeeze-and-excitation, HardSwish, `pre_classifier`);
  at width 1.0 the channels and parameters of torchvision. Its default learning rate is 0.05.

### Distributed train_compare and the five boards

- **`train_compare` runs distributed**: the device library takes a transport and a
  partition table (`RunOptions::cluster`, `CaseWorker`); the host program simulates a
  cluster (`edgeist-train-compare --nodes N [--split ...] [--cuts]`), the firmware builds a
  node from `EDGEIST_BOARD_PEERS`, `EDGEIST_BOARD_NODE_INDEX` and `EDGEIST_BOARD_SPLIT`.
  Workers embed no data set. A worker frees the layer table of the parsed case before its
  runtime parses the model again (with 80 layers the MCBSTM32F200 ran out of heap).
- **Stacked LSTM and GRU** in `train_compare` (`--num-layers`, `--dense-layers`), exported as
  one recurrent layer per level, so a deeper model spreads over more nodes.
- **`examples/train_compare/cluster_test.py`** runs a scenario end to end on the boards of
  a lab (`lab_5boards.json`): export, PC training, host run on one device and on an
  in-process cluster, one firmware per board with the measured arena, flashing, capture
  of the coordinator, comparison, `result.json` and `summary.md`. Scenarios
  `mobilenet_v1`, `mobilenet_v2`, `mobilenet_v3`, `lstm`, `gru`, `largest_5`, `largest`.
  New CTest flows run MobileNetV3 and five-node clusters of every architecture on the host.
- **Test status on a display**: the MCBSTM32F200 shows a log of the test status on its TFT
  (HX8347-D over the FSMC, `board/display.c`, X11 font `8x13`). Every board listens on UDP
  port 7010 (`edgeist_net_status.c`, `EDGEIST_BOARD_STATUS_PORT`) and hands the lines to
  `board_status_line()`; `edgeist_net_status()` broadcasts a line; PC tool
  `boards/common/tools/net_status.py`. The display board takes part in a distributed run as
  the last node when the case fits into it, otherwise it shows the status only. An abort
  (for example no heap) is shown on the display.
- **A cluster node waits for its network link without a time limit** (default and
  `train_compare` firmware) and says so every 30 s. Before, a node gave up after 30 s; on
  the NUCLEO-F767ZI, whose PHY sometimes comes up without its configuration after a reset,
  that once left a node out of a five-board run.

### Board firmware

- **`boards/frdm-mcxn947/tools/mcxn_flash.py` selects SWD itself.** After power-on (also into
  ISP mode) the debug port of the MCXN947 is in JTAG mode, and the raw probe connection of
  `unlock` sent no SWJ sequence: every SWD access got no ACK until an earlier pyOCD session
  had left the port in SWD mode. The script now sends the switch sequence (line reset,
  JTAG-to-SWD, line reset) before it reads DPIDR (found in the board run of 2026-11-20).
- **`boards/` replaces `examples/stm32-h563zi`.** Everything board-specific is in
  `boards/<name>/` with the same layout on every board (`startup/`, `board/`, `network/`,
  `edgeist/`, `drivers/`); the application, `main()` and the network layer are shared in
  `boards/common/` (`boards/README.md`). The board code is written by hand; STM32CubeMX is
  no longer part of the build.
- **Interfaces.** `edgeist_board.h` (clock, console, LEDs, UID), `edgeist_netif.h` (the
  network interface driver of a board) and `edgeist_net.h` (generic network attachment on
  lwIP, or none). `boards/<name>/edgeist/board_platform.hpp` selects the Edgeist drivers of
  the chip.
- **Application split** into `inference.cpp`, `retraining.cpp` and `app_default.cpp`; the
  same code on every board.
- **NUCLEO-F767ZI** (`boards/nucleo-f767zi`, presets `nucleo-f767zi-*`): ST HAL 1.3.3,
  216 MHz, D-cache with non-cacheable DMA RAM, `platform/stm32f7` (`Stm32F7FlashDriver`,
  `CycleTimer`) with a host test of its sector map. Run on the board: inference,
  retraining, A/B checkpoints (also a reset during a commit), `train_compare` PASS.
- **FRDM-MCXN947** (`boards/frdm-mcxn947`, presets `frdm-mcxn947-*`): MCUXpresso SDK subset,
  150 MHz, `platform/mcxn` (`McxnFlashDriver`: ROM erase, FMU phrase programming, ECC-safe
  reads; `CycleTimer`) with a host test; `tools/mcxn_flash.py` for flashing through the debug
  mailbox. Run on the board: inference, retraining, A/B checkpoints including resets during a
  commit, `train_compare` PASS.
- **NUCLEO-N657X0-Q** (`boards/nucleo-n657x0-q`, presets `nucleo-n657x0-q-*`): ST HAL 1.4.0,
  800 MHz (see below), firmware runs from SRAM: loaded by the debugger in development boot
  (`tools/n6_load.sh`) or by a signed boot loader from the external flash (`loader/`,
  `tools/n6_flash.sh`); checkpoints in the external NOR flash (`platform/stm32n6`:
  `XspiNorFlashDriver` over `nor_port.h`; `board/board_nor.c` on ST's BSP); Ethernet ETH1. Run
  on the board: inference, retraining, `train_compare` PASS, checkpoints across resets, resets
  during a commit and a power cycle, boot from flash.
- **Network on every board** (`boards/common/network/lwip`): an echo service on UDP and TCP
  port 7 (`edgeist_net_echo.c`, `EDGEIST_BOARD_ECHO_PORT`) and an announcement of the address to
  the laptop, a UDP broadcast to port 7007 every 5 s (`EDGEIST_BOARD_ANNOUNCE_PORT`). Without a
  DHCP answer a stand-alone board takes a link-local address (lwIP AutoIP) and keeps asking,
  instead of the one static address every board shared. New `edgeist_net_address()`. PC tools
  `boards/common/tools/net_discover.py` (lists the boards, `--echo` tests them) and
  `net_echo.py`; host test `edgeist_net_echo_tests`. Run over Ethernet on all four boards:
  DHCP, ping, UDP echo, 2 MB TCP echo at 6.6 to 7.3 MB/s (FRDM-MCXN947: 4.0 MB/s).
- **Network fixes found on the boards.** DHCP did not start when the cable was already in at
  power-up (the drivers report that link from `board_netif_init()`, before the link callback
  was set). Every ping reply had a wrong ICMP checksum (`CHECKSUM_GEN_ICMP` must be 0 with the
  MAC's checksum insertion). The ST drivers split every frame over 1000 bytes across two receive
  descriptors, which delayed such frames and stalled TCP: the receive buffers now hold a whole
  frame (1536 bytes) on the NUCLEO-F767ZI, -H563ZI and -N657X0-Q.
- **Cluster over Ethernet on four different boards.** A four-node cluster (NUCLEO-H563ZI as
  coordinator, NUCLEO-F767ZI, NUCLEO-N657X0-Q, FRDM-MCXN947 as workers, a 784-16-16-10 MLP
  split into 1, 2, 1 and 2 layers) trains with the same losses and predictions as one board,
  and commits its checkpoint on all four boards in 1.4 to 3.1 s. Fixed on the way: the
  `lwip_tcp` transport now uses TCP keepalive (`LwipTcpOptions::keepalive_*`,
  `LWIP_TCP_KEEPALIVE`); before, a reset coordinator waited forever because the workers never
  noticed that their old streams were dead.
- **NUCLEO-N657X0-Q at 800 MHz**, the maximum of the STM32N657 (voltage scale 0, external SMPS
  in overdrive through PB12): inference 317 instead of 410 us per sample, `train_compare` PASS
  at 8.35 ms per sample. `N6_PROBE` selects the STLINK when several are connected; `n6_flash.sh`
  verifies what it wrote. `tools/mcxn_flash.py` picks the MCU-Link among other probes and reads DPIDR first after a line reset.
- **Keil MCBSTM32F200** (`boards/mcbstm32f200`, presets `mcbstm32f200-*`): STM32F207IG,
  Cortex-M3 without FPU (soft-float presets), 120 MHz from the 25 MHz crystal, ST HAL 1.2.9.
  `platform/stm32f2` (`Stm32F2FlashDriver`: mixed sector sizes, ART data cache reset after
  erase and program; `CycleTimer`) with a host test of its sector map. A register-level
  Ethernet driver that uses only the IEEE 802.3 PHY registers (the board exists with a
  ST802RT1A or a KSZ8081RNA; the F2 HAL waits for a link inside `HAL_ETH_Init`). No serial
  console: `printf` goes into an RTT buffer that `tools/console.py` reads through OpenOCD;
  `tools/flash.sh` and `tools/mcbstm32f200.cfg` for a Keil ULINK-ME or ULINK2 (CMSIS-DAP,
  distribution OpenOCD). Run on the board: inference, retraining, A/B checkpoints including
  resets during a commit, `train_compare` with a GRU (PASS), Ethernet with DHCP, echo and
  announcement (TCP echo 4.0 MB/s).
- **`edgeist_firmware_options(... ARENA_BYTES n)`** sets a board's default arena (the
  MCBSTM32F200 has 128 KiB of RAM), and **`edgeist_firmware(... LWIP_DEFINITIONS ...)`**
  overrides lwIP options such as `MEM_SIZE` and `PBUF_POOL_SIZE` for one board
  (`lwipopts.h` now only sets `MEM_SIZE` if it is not defined).
- **Link handling made robust**, after a NUCLEO-F767ZI whose LAN8742A PHY had reset itself
  (MODE 000 from its strap pins: 10 Mbit/s half duplex without auto-negotiation, kept over
  resets of the board) answered pings but not TCP:
  - `boards/common/drivers/lan8742/src/lan8742_guard.c`: `lan8742_guarded_link_state()`
    restores the advertisement, auto-negotiation and MODE 111 of a PHY that lost them; used
    by the NUCLEO-F767ZI, -H563ZI, -N657X0-Q and the FRDM-MCXN947. The MCBSTM32F200 driver
    does the same with the IEEE registers.
  - The link check of every driver follows changes of speed and duplex mode while the link
    stays up (before, only a lost and regained link changed the MAC), empties the receive
    ring before it stops the MAC, and the ST boards retry a frame after a collision in half
    duplex (the HAL default dropped it).
  - `edgeist_net_lwip.c` keeps the address when the link is lost and lets lwIP confirm it
    with the DHCP server when the link is back (before: `dhcp_stop()`, which removed the
    address and aborted every TCP connection, and a new DHCP discovery). A 30 MB TCP echo now
    survives a PHY that renegotiates in the middle of it.
  - `net_discover.py --echo` prints each board's heading before its results.
- **Cluster of all five boards** (NUCLEO-H563ZI coordinator; NUCLEO-F767ZI, NUCLEO-N657X0-Q,
  FRDM-MCXN947, MCBSTM32F200 workers; the 784-16-16-10 MLP on 1, 1, 1, 1 and 2 layers): the
  same losses and predictions as one board, checkpoints on all five in 1.7 to 1.8 s, sessions
  after coordinator and worker resets. Workers with little RAM get a small arena; the
  MCBSTM32F200 uses a TCP window of two segments in cluster builds (`lwipopts.h` now only sets
  `TCP_WND` if the board did not).
- **lwip_tcp: a node that restarts while connected can join again.** The listening side
  refused the new streams of a restarted node as a duplicate while its old stream still
  counted as up (a reset board sends no RST), and the connecting side never tried again a
  stream that had been up and then broke (it stayed `Lost`). Both made a five-board cluster
  hang in `connect()`; the coordinator stopped with `session handshake failed: Timeout`. Now
  the new stream replaces the old one, and a broken stream is retried during `connect()`
  (host test `test_restart_during_connect`).
- **`NodeConfig::session_timeout_ms`** (30 s): how long `start_session()` waits for each
  worker's `SessionAck`. Before, the I/O timeout of 2 s applied, shorter than a worker may
  need to finish connecting to the other workers after a restart.
- **NUCLEO-H563ZI fixes**, found on the board: the OTP/RO area (device UID) is made
  non-cacheable by the MPU before the ICACHE is enabled (reading the UID for the MAC
  address ended in a bus fault); `HAL_ETH_Init` no longer runs twice.
- Presets renamed `stm32h563zi-*` → `nucleo-h563zi-*`; the firmware is
  `build/<preset>/boards/nucleo-h563zi/edgeist-nucleo-h563zi.elf`. `EDGEIST_BOARD` is the
  name of a directory under `boards/`.

## 2.1.0

Everything that changed since version 2.0.0, the published state `c31c625`. The work came
in two parts: the features that the refactoring to version 2 had dropped were brought back
(`doc/restore_plan.md`), and support for MobileNetV1/V2, LSTM and GRU was added
(`doc/next_version_plan.md`; its section 8 says per work package what was built and what
was not verified).

**Not verified:** nothing of this version was built with `arm-none-eabi-gcc` or run on
hardware, and no part of the Python tooling was run with PyTorch. `README.md`,
"Verification status", lists what was executed and how.

### Restored features

- **Loss functions.** `TrainingConfig::loss` selects cross-entropy on probabilities
  (default), softmax cross-entropy on logits, mean squared error and sigmoid binary
  cross-entropy. A `Softmax` layer has a real backward pass (Jacobian) wherever it is not
  fused with the cross-entropy loss.
- **Checkpoints.** `CheckpointManager` keeps retrained weights in two A/B flash slots with
  CRC32, sequence number and model fingerprint, falls back to the factory image, and
  survives a power cut at any byte (`doc/checkpointing.md`). `SimulatedFlashDriver` for
  hosts and tests, `Stm32H5FlashDriver` for the STM32H5 family.
  `TrainingConfig::trainable_storage` is enforced by `ModelRuntime::init`.
- **Partitions.** A `ModelRuntime` can own a contiguous range of layers
  (`PartitionConfig`); `forward_partition`, `backward_partition` and
  `loss_backward_partition` connect the ranges.
- **Distributed training and inference.** `edgeist::distributed`: framed wire protocol with
  CRC, `Coordinator` and `Worker`, weight synchronisation, two-phase checkpoint commit over
  all nodes (`doc/distributed_protocol.md`).
- **Transports.** `host_loopback` (in process, with fault injection), `posix_tcp`,
  `lwip_tcp` (lwIP raw API, no RTOS) and `w5500` (WIZnet ioLibrary); lwIP 2.1.2 and the
  ioLibrary are vendored under `third_party/` (`doc/transports.md`).
- **NUCLEO-H563ZI firmware** on the version 2 libraries: inference, a training round, a
  checkpoint, timing and a memory report on the serial console; one node of a cluster of
  boards with `EDGEIST_BOARD_PEERS` (`doc/stm32h563zi.md`).
- **Desktop MNIST.** `edgeist-desktop` trains and evaluates on packed MNIST files, with
  checkpoints in a directory; `examples/distributed_host` runs one model in several
  processes over TCP.
- **CI** builds the firmware with the GNU Arm toolchain and checks that the libraries are
  compiled without exceptions and RTTI.

### MobileNet, LSTM and GRU support

Runtime:

- **Activation module** (`activations.hpp`): ReLU, ReLU6, Sigmoid, Tanh, HardSigmoid and
  HardSwish, shared by the standalone layers (ids 6 and 12 to 16), by fused activations in
  `Linear`, `Conv2d` and `Add`, by the recurrent gates and by the BCE loss
  (`doc/activations.md`).
- **Model format layout 3** next to layout 2: 16-bit layer numbers (up to 4096 layers),
  16-bit `groups`, fused activations, a bias encoding of its own, quantisation scales and
  zero points per tensor, weight scales per layer or per output channel, binary and
  recurrent layer headers (`doc/file_format.md`).
- **Convolution**: grouped convolution with any number of groups, dedicated loops for
  depthwise and pointwise layers and for every data type, matrix kernels shared by
  `Linear` and the recurrent layers (`doc/convolution.md`).
- **Graph execution**: the predecessor table is executed, with `Add` layers, skip
  connections and parallel branches; tensors are held by lifetime; gradients are summed at
  forks; partition cuts must not cut a skip connection (`doc/graph_execution.md`).
- **LSTM and GRU** layers with a state per layer (`RecurrentStateMode`,
  `ModelRuntime::reset_state()`), head training behind frozen recurrent layers, truncated
  back-propagation through time (`TrainingConfig::bptt_window`) and gradient clipping
  (`TrainingConfig::gradient_clip_norm`, for every model) (`doc/recurrent_layers.md`).
- **Quantisation from the model**: zero points, scales per tensor, weight scales per layer
  and per channel, float32 bias; `inference_u8()` and `train_sample_u8()` take 8-bit
  samples (`doc/quantisation.md`).
- **Frozen parameter blocks** are read in place from the model image. Only trainable
  blocks are in the trainable image, in its SRAM copy and in a checkpoint.
- **Memory of partial training**: `LastLayerTraining` and `FrozenLayerTraining` keep
  memory for the backward pass from the first trained layer on, not for the whole model
  (`doc/on_device_training.md`, `doc/memory_budget.md`).
- Training covers every executed layer type (`doc/on_device_training.md`, "What can be
  trained").

Distributed stack:

- **Protocol version 2**: `ResetState` and `GradientNorm` messages, the clip factor in
  `Update`, `Backward` without a gradient where nothing in front of the sender is trained.

Exporter (`nmcm`):

- A framework-neutral model graph with a numpy reference executor, passes (BatchNorm
  folding, activation fusion, splitting of stacked recurrent layers, int8 calibration) that
  are each verified with the executor, a writer and a reader for layouts 2 and 3, and two
  PyTorch front ends (forward hooks, `torch.fx`) (`doc/exporter.md`).

Examples and tools:

- `examples/train_compare`: export a MobileNet, an LSTM or a GRU with data and a recipe,
  train it on the PC and with the runtime (host program or NUCLEO-H563ZI firmware,
  `-DEDGEIST_BOARD_APP=train_compare`), and compare the two runs step by step.
- `tools/validate_model.py` validates layouts 2 and 3 and is tested against the C++
  reader.
- Golden model: one module per topic (`tools/golden_*.py`); `tools/run_host_presets.sh`
  builds and tests the five host presets.
- Tests: exporter cross-check against the runtime, end-to-end tests of whole networks,
  comparison with version 2.0.0 on layout-2 models, board budget of the reference models
  (`doc/testing.md`).

### Behaviour changes

- **Adam with batches of different sizes.** The time step of the bias correction is now
  the number of optimizer steps. Up to 2.0.0 it was derived as
  `max(1, trained samples / samples of this batch)`, which is the step number only when all
  batches have the same size. Runs with equal batches, and SGD and momentum in every case,
  are bit for bit unchanged. `RuntimeStats::optimizer_steps` reports the count.
- **Loss and last layer must fit.** `ModelRuntime::init` rejects a training mode whose loss
  does not fit the last layer. A model that ends in logits was trained by 2.0.0 with the
  cross-entropy on probabilities applied to the logits; it now needs
  `LossKind::SoftmaxCrossEntropy` (or another fitting loss), and `init` returns
  `InvalidArgument` otherwise.
- **Softmax in front of other layers.** The backward pass of a `Softmax` layer that is not
  the last layer is its Jacobian. 2.0.0 passed the gradient through unchanged; training
  results of such models differ.
- **Gradient at the input of a partition.** `backward_partition()` and
  `loss_backward_partition()` return `InvalidArgument` when the caller asks for the
  gradient at the input of a range that the backward pass is not planned through
  (`ModelRuntime::provides_input_gradient()`). This affects `LastLayerTraining` and
  `FrozenLayerTraining` on partitions in front of the first trained layer; such a
  partition passes an empty span.
- **Memory of `LastLayerTraining` and `FrozenLayerTraining`** is smaller or equal, never
  larger; `MemoryReport` and the arena use differ from 2.0.0 accordingly. Results are bit
  for bit the same. `FullTraining` and inference plan what they planned.
- **Model validation reads more.** The `version` field selects the layout: a major number
  `03` is read as layout 3 and a larger one is rejected, where 2.0.0 ignored the field.
  Predecessor tables have a meaning: a layer reads the layers its table names, the element
  counts are checked along the table, and a layer with one input has at most one entry
  (2.0.0 required an entry to name an earlier layer and executed the plain chain whatever
  the table said). The layer ids 12 to 16 are known in layout 2 as well, so a file that
  2.0.0 rejected for such an id can now be valid.
- **Writers write layout 3 by default**: the exporter, the model builder of the tests and
  the tools. Layout 2 is still written on request (`--layout 2`).
- **Protocol version 2.** Nodes of version 1 and version 2 refuse each other's hello.
  (Version 1 existed on the restore branch only; 2.0.0 had no distributed stack.)
- **Exporter internals replaced.** The per-layer encoder classes (`nmcm_common.layers`),
  `Header`, `HexConverter`, `Masks` and the copied `torchsummary` are gone. Exported
  models differ from those of the previous exporter where that one was wrong:
  trainable biases, non-square tensors, tuple kernel sizes, evaluation mode, layers
  without bias (`doc/exporter.md`, section 10).
- **Default partition tables** of the firmware and of `examples/distributed_host` are
  placed on valid cuts only.

### Fixes

- `tools/validate_model.py` of 2.0.0 rejected every valid model, including the MNIST
  model of the repository (it read a header of 34 instead of 36 bytes).
- The package settings of the `nmcm` tools named a `src` directory that does not exist;
  their `pyproject.toml` files now find the packages.

### Compatibility

- **Layout-2 models load and run unchanged.** For the models of
  `tools/make_legacy_models.py` (MLP, CNN, BatchNorm, separable convolution, logits; fp32,
  fp16, int8) the runtime gives the same bits as 2.0.0 for inference, for `FullTraining`
  memory and for training with equal batches; `tests/legacy_parity_changes.txt` lists
  every result that differs, grouped by the behaviour changes above
  (`doc/testing.md`, "Comparison with version 2.0.0").
- The program of that comparison (`tests/legacy_parity_probe.cpp`) compiles unchanged
  against 2.0.0 and against this version: the calls of 2.0.0 it uses (`ModelView`,
  `ModelRuntime`, `MemoryPlanner`, `ScratchArena`, `SramStorage`) are still there.
  `TrainingConfig`, `MemoryReport`, `RuntimeStats`, `LayerInfo` and `ModelInfo` gained
  fields whose defaults keep the old behaviour.
- Checkpoints hold the trainable image as before. The optimizer state is not part of a
  checkpoint; it starts from zero at `ModelRuntime::init`.
