# Edgeist demo dashboard

A web page on which a demonstration is put together, put on the boards and run:

```text
 data sources            processing nodes                    data sinks
 boards with sensors ──► one model, its layers divided  ──►  boards with a display,
 (their own samples,     among one or more boards; they      which show the class that
 or raw values sent      infer, train and keep the weights   is recognised, and nothing
 to the head)                                                else; this page, always
```

Such a configuration is a **profile**. A profile names the boards with sensors and which of their
channels are used, the model (defined on the page, loaded, or kept after a training), the boards
that run the model and the layers of each, the boards that show the result, and how the training
runs. It is saved, opened again, changed and saved under another name. The gesture showcase
([`examples/gestures`](../../../../examples/gestures/README.md), S1 of the roadmap) is shipped as
three profiles: on one board, split over two, and rebuilt with two boards that only send raw
values and three boards that compute.

The boards do the computing: every inference, every training step and every checkpoint, for the
initial training as for a later one. The PC builds and flashes, tells the head which class is
being shown (a click on *Teach*), and reads what the boards answer. Of a model it only writes the
files: for one that is defined on the page it draws random start weights, and no step of a
training is computed on it. A short guide through one whole run, in German:
[`doc/de/edgeist_demo_dashboard_kurzanleitung.pdf`](../../../../doc/de/edgeist_demo_dashboard_kurzanleitung.pdf).

It stands beside the showcase dashboard (`../edgeist_dashboard.py`, port 8090, a running
showcase) and the control dashboard ([`../control_dashboard`](../control_dashboard/README.md),
port 8091, tests of the lab), looks like them, and uses the control dashboard's parts for the lab
(lab files, announcements, USB) and for the memory plans (`edgeist-plan-model`).

## Start

```bash
python3 boards/common/tools/demo_dashboard/demo_dashboard.py          # then open http://127.0.0.1:8092
```

| Option | Default | |
| --- | --- | --- |
| `--port` | 8092 | HTTP port (the other dashboards have 8090 and 8091; all three can run at once) |
| `--bind` | 127.0.0.1 | 0.0.0.0 serves the network too |
| `--data` | `build/demo_dashboard` | folder of the saved profiles, the models and the builds |
| `--lab` | `examples/train_compare/lab_mixed.json` | lab file with the boards (repeatable); the probe serials and MAC addresses of a lab come from `lab.local.json` beside it (`../lab_file.py`) |
| `--host-build` | `build/host-release` | host build whose runtime library the planner is built against |
| `--no-listen` | | do not listen for the announcements, the status lines and the results of the boards |

It needs the host build of the repository (`cmake --preset host-release && cmake --build --preset
host-release`), Python 3 with NumPy and a C++20 compiler, as the control dashboard does. The page
has no external resources; the server is the standard library.

Looking and checking touch no board: the dashboard listens for announcements (UDP 7007) and for
status lines and results (UDP 7010; the results are what the displays show). *Build only* touches
none either. *Build and flash* flashes after a
confirmation; a session and *Collect from the nodes* talk to the command port of the boards
(UDP 7012).

## The page

The boards are on the left. On the right are the nine sections of a profile, in the order a
profile is made in: *Profile*, *Data sources*, *Model*, *Processing nodes*, *Data sinks*,
*Checks*, *Deploy*, *Training*, *Weights*. **One section is unfolded at a time**: a click on
another one opens it and closes the one that was open (a click on the open one closes it too).
The open section has the room of the page, so its fields and letters are large. A folded section
says in one line what it holds (the sources with their channels, the model with its inputs and
outputs, the nodes with their layers, the state of the last deploy, what was taught) and carries
a mark where something is to do: *changed*, *has to be created again*, *1 error*, *done*,
*connected*. The marks in the head line (*fits* or the number of errors; a running deploy) open
*Checks* and *Deploy*. The page remembers the open section over a reload.

* **Boards** (left): this PC (a sink, always) and the boards of the lab file: online (their
  announcement), on a USB port, or neither (folded into *Not available now*), each with its job
  in the profile (*source*, *head*, *worker*, *sink*) and the sensors it has. A board is
  **connected** when it is in the network or on a USB port of this PC: only connected boards are
  offered as sources, nodes and sinks. A board of an opened profile that is not connected is
  marked *not connected*; it stays in the profile until it is taken out.
* **Profile**: name and notes. The *Profiles* menu: new, open (the shipped ones and the saved
  ones), save, save as, download as JSON, load from a JSON file, delete (moved to the trash
  folder). Ctrl+S saves. A shipped profile is a starting point: it is saved under `--data`, never
  written back.
* **Data sources**: the connected boards with sensors, each with its sensors and their channels to tick
  (the parts and channels come from `boards/<board>/board/sensors.c`, see `catalog.py`). A source
  that is node 0 is read by the head itself; every other source sends its raw values to the head
  and runs no model. With several sources: *fused* (their channels side by side are one window,
  with one class) or *separate* (one window per source, each classified by the same model; the
  sources then need the same number of channels).
* **Model**: what the model gets of a window (*statistics*: mean and standard deviation of every
  channel; *samples*: every value in time order), the window and the rate, the names of the
  classes, and the model: *Define a model…* opens the **layer editor** (below: the layers one by
  one, each with its type and its settings), *Edit its layers…* opens it with the layers of the
  model the profile has; or a model of the store, one of the repository, or its two files. The
  layers are drawn with the node that runs each. A model gives one output per class and reads
  what the sources and the input give it: when the classes (or the sources, the window, the
  input) are changed after the model was made, the page says so below the classes, in the mark
  of the section and under *Checks*, with what to do (below, *A change of the classes*).
* **Processing nodes**: the connected boards that run the model, in node order, with the layers of each
  (on the valid cuts of the model; *Divide evenly*), the RAM its part needs against what the board
  has, and whether the board can keep the trained weights. Below it the training: which layers
  are trained, optimizer, learning rate, micro batch, BPTT window, gradient clipping, rehearsal.
* **Data sinks**: the connected boards with a display; this page is always one. A display shows
  the class the head recognises (of every stream, with its probability) and nothing else: no
  status lines, no addresses. A profile without a display board shows the result on the page only.
* **Checks**: every error, warning and note as a sentence with its numbers, and for every board
  what is built for it (its job, its address, the settings of its firmware).
* **Deploy**: *Build only*, *Build and flash…*, *Stop*; the state of every board and the log. A
  deploy takes the profile as the page shows it: it is saved first, in its file, or under a name
  made from the profile's name when it was never saved. The buttons are there whenever the checks
  have no error; *Build and flash…* also needs every board that gets a firmware to be connected,
  and says which one is not. *Stop* is for a deploy that is running. Before it touches a board,
  *Build and flash…* asks: the boards with their jobs, and what happens to the weights the nodes
  hold. Every question of the page is a dialog of the page itself (`ask()` in `static/app.js`),
  not the browser's `confirm()` or `prompt()`: a browser that is built into another program may
  answer those with "cancel" at once without showing anything, and then the button does nothing
  (below, *The questions of the page*).
* **Training**: *Connect to the head*, then what every stream is recognised as (class,
  probability, the last windows), the sources and what arrived of them, a button per class to
  teach it and to check it, *Guided session* (every class taught, every class checked, saved),
  *Save*, *Forget*, **what was recorded so far** (how many measurements, samples and windows, how
  long the longest and the shortest measurement were, every class with its share, every
  measurement as a bar, and the mean and the deviation of every channel as a picture; below, *What
  was taught*), the results, the loss of the micro batches, what a display of the network
  shows at the moment, the status lines of the network (sources, cluster, the steps of a session;
  the displays do not show them), and what the other nodes and the sources say of themselves.
* **Weights**: *Collect from the nodes* reads the weights and biases from every node and keeps
  them as a model of the store; the table says what every block holds. Weights in the store can
  become the profile's model, or be flashed onto the nodes at once.

## A profile

```json
{
  "format": "edgeist-demo-profile", "version": 1,
  "name": "S1 rebuilt: two boards send raw values, three boards compute", "notes": "",
  "application": "sensors",
  "lab": "examples/train_compare/lab_mixed.json",
  "sources": [
    {"board": "c6", "kind": "codecell-c6", "channels": ["accel_x", "accel_y", "accel_z", "gyro_x", "gyro_y", "gyro_z"]},
    {"board": "psoc", "kind": "psoc-edge-e84-ai", "channels": ["accel_x", "accel_y", "accel_z", "gyro_x", "gyro_y", "gyro_z"]}
  ],
  "fusion": "separate",
  "input": {"kind": "statistics", "window": 25, "rate_hz": 25},
  "classes": ["Ruhe", "Kippen", "Schütteln"],
  "model": {"path": "examples/gestures/motion6"},
  "nodes": [
    {"board": "f767", "kind": "nucleo-f767zi", "first": 0, "last": 1},
    {"board": "h563", "kind": "nucleo-h563zi", "first": 1, "last": 2},
    {"board": "mcxn", "kind": "frdm-mcxn947", "first": 2, "last": 4}
  ],
  "training": {"mode": "full", "frozen_prefix": 0, "optimizer": "sgd", "learning_rate": 0.2, "batch": 5,
               "bptt_window": 0, "clip_norm": 0.0, "rehearsal": true},
  "sinks": [{"board": "mcb", "kind": "mcbstm32f200"}, {"board": "heltec", "kind": "heltec-wifi-kit-8"}],
  "session": {"teach_seconds": 15, "check_seconds": 8, "countdown_seconds": 3}
}
```

| Field | |
| --- | --- |
| `sources` | boards with sensors by their name in the lab file, in the order their channels have in the model input; `channels` names the channels that are used |
| `fusion` | several sources: `fused` or `separate` |
| `input` | `kind`: `statistics` (2 × channels model inputs) or `samples` (window × channels); `window` in samples, `rate_hz` |
| `classes` | the names of the classes; the model has as many outputs |
| `model` | `id`: a model of the store (`<data>/models/<id>`); in a shipped profile `path`, a directory of the repository with `model.hex` and `model_trainable.hex`, which the dashboard takes into its store |
| `nodes` | the boards that run the model, in node order (node 0 is the head), each with its layers `[first, last)` |
| `training.mode` | `full` (every layer), `frozen_prefix` (from layer `frozen_prefix` on), `last_layer`, `inference` (the firmware is built without training) |
| `training` | `optimizer` (`sgd`, `momentum`, `adam`), `learning_rate`, `batch` (windows per optimizer step), `bptt_window` (time steps the backward pass covers in LSTM and GRU layers), `clip_norm` (largest norm of a micro batch's gradient, 0: not limited), `rehearsal` (keep windows of every taught class and train them along) |
| `sinks` | boards with a display: they show the class the head recognises (an empty list: the page only) |
| `session` | the times of a teaching session on the page |

A board has one job. The head may read its own sensors (it is then a source too); a worker and a
sink cannot be sources. `profiles.py` holds the format, `profile_checks.py` the rules.

The shipped profiles (`examples/gestures/profiles`):

| Profile | Sources | Nodes | |
| --- | --- | --- | --- |
| `s1_c6.json` | CodeCell C6, 8 channels | CodeCell C6, every layer | the showcase as `examples/gestures/prepare.py` builds it |
| `s1_c6_psoc_split.json` | CodeCell C6, 8 channels | CodeCell C6 [0, 2), PSOC Edge E84 AI Kit [2, 4) | one model over two boards on WLAN |
| `s1_raw_three_nodes.json` | CodeCell C6 and PSOC kit, 6 motion channels each, raw, separate | NUCLEO-F767ZI [0, 1), NUCLEO-H563ZI [1, 2), FRDM-MCXN947 [2, 4) | the sensor boards only collect, three boards compute |

## What a board runs

Every board of a profile except a sink runs the sensor application (`EDGEIST_BOARD_APP=sensors`,
[`examples/sensors/README.md`](../../../../examples/sensors/README.md)), built for its job:

| Job | Firmware | Address |
| --- | --- | --- |
| *alone*: the only node | the model, on the samples of its own sensors, of sources, or of both | DHCP; the address of the lab file when sources send to it |
| *head*: node 0 of several | takes the samples, builds the windows, runs its layers and leads the workers through every inference and every training step (`edgeist/distributed/node.hpp`) | its address of the lab file |
| *worker*: another node | its layers, for the head; it trains and keeps their weights | its address of the lab file |
| *source* | `EDGEIST_BOARD_SENSOR_ROLE=source`: reads its sensors and sends every sample to the head (UDP 7014); no model | DHCP |
| *sink* | its default firmware, which shows on its display the class the head sends into the network (UDP 7010), and nothing else | DHCP |

A changed profile reaches the boards by building and flashing, as in the control dashboard: job,
partners, division and model are settings of a firmware build (*Checks* lists them for every
board). `deploy.py` does it, from the page or by hand:

```bash
python3 boards/common/tools/demo_dashboard/deploy.py --profile examples/gestures/profiles/s1_raw_three_nodes.json --build-only
python3 boards/common/tools/demo_dashboard/deploy.py --profile build/demo_dashboard/profiles/<file>.json
```

1. **Profile and model.** From the page the profile is saved first: a run reads a file. The
   profile is checked as the page checks it; an error stops the run.
   The memory of every node's layers is planned with `edgeist-plan-model`, and its arena is sized
   from that plan (plus 15 % and 2 KiB, as `cluster_test.py` sizes it).
2. **Builds**, one directory per board and job (`<data>/builds/<board>-node`, `-source`,
   `-sink`), with the build and flash functions of `examples/train_compare/cluster_test.py`.
   A firmware that does not fit its board fails here. *Build only* ends here.
3. **Boards.** Every board that gets a firmware must be connected to this PC (the page refuses
   to start otherwise and names the board). Nobody else may answer on the addresses of the nodes (`net_addresses.py`); no
   other program may use the boards. The head is flashed first (a head of an earlier profile
   that still ran would take the new workers into its cluster), then the workers, then the
   sources. Then every board is asked with `info` until it runs its part of the profile (its
   job, its node number, the model's fingerprint) and the head has its session with the workers.
4. **Weights.** Unless *keep the weights the nodes hold* is ticked, the head takes the weights of
   the flashed firmware on every node (`forget`) and saves them (`save`), so that a checkpoint
   of an earlier training of the same model is not what the nodes start with.

A run's folder, `<data>/deploys/<time>-<profile>/`, holds `state.json` (what the page shows),
`deploy.log`, the profile as it ran and the log of every configure, build and flash.

## Training, and keeping the weights

A session (`link.py`, class `Session`) talks to the head only. *Teach* sends `label <k>` for the
time of the step and `label off` at its end; while the label stands, the head trains every new
window with class *k* through all nodes, and one kept window of every other class along with it.
*Check* counts in how many windows the class is recognised. *Save* is `save`: on one board a
checkpoint, in a cluster a two-phase commit on every node. After a reset or a power cycle every
node loads its checkpoint, and the head finds the same generation on all of them when it starts
its session. Retraining is the same session later: the weights are those of the last checkpoint.
The kept windows are in the head's RAM; after a reset, *kept* shows 0 for every class, and a
class that is to stay should be shown again briefly before another one is taught.

**Where the weights cannot be kept.** A node keeps its checkpoints in a flash region of its
board (two slots), and every node of a cluster holds the complete trainable image. The page
compares the image with a slot of every node while the profile is configured
(`profile_checks.checkpoint_capacity()`: half of the `CHECKPOINT` region of the board's linker
script, or of the `edgeist` partition, minus 128 bytes) and says so:

> Node 1 (h563) cannot keep the trained weights: a checkpoint slot of the board holds 65,408
> bytes, the trainable image has 78,860.

The profile still runs: such a node starts with the weights of its firmware and says
`persistent=0`, the model is trained on the nodes as before, in their RAM, and `save` is refused
with the reason. What was learned is then kept by the **Weights** menu:

* *Collect from the nodes* asks every node for the blocks of the trainable image that its layers
  train (`weights <offset> <bytes>`, at most 448 bytes per answer), checks them against the
  CRC-32 the node reports (`info`: `crc=`) and puts the image together. It is stored as a model
  whose model image is the profile's and whose weights are the collected ones; the table shows
  every block (weights and bias of each layer: how many values, their range, how many bytes
  changed since the flash).
* *Flash the nodes…* builds every node with such weights as the weights of its firmware and
  flashes it: the nodes start from them again.

Collecting works on every profile; where the nodes keep their weights it is a copy on the PC.

## What was taught: the book of a training

The boards learn, and nothing of their samples reaches this PC. What the page shows under
*Recorded so far* is counted by the head and kept in a book on the PC.

A **measurement** is what the head took while one class was shown to it: from `label <k>` to
`label off`, so one press of *Teach* (or one class of a guided session). The head counts it
itself (`boards/common/app/app_sensors.cpp`):

| Of a measurement | Counted how |
| --- | --- |
| its length | the head's clock between the two commands (a step of 15 s is 15.0 s, whatever the network did to the commands) |
| its **samples** | one per tick of the head's clock and taught stream: what its sensors (or its sources) delivered while the class was shown, 25 per second in the shipped profiles |
| its **windows** | the windows of the taught class that went through the training, one every half window; beside them the kept windows of the other classes that were trained along (rehearsal) |
| every channel | the mean, the standard deviation, the smallest and the largest of its samples, in the unit of the channel (running mean and squared differences, so that a long measurement keeps its digits in a float) |

After every class it had taught, the session asks the head (`measured`, then `measured
mean|dev|min|max <stream>` for every taught stream: five short answers) and writes the measurement
into the book, with the names and units of the channels (the head knows those of its own
sensors; those of a source that sends its samples come from the profile). The numbers are the
head's, so a lost datagram does not change them.

**The book** (`recordings.py`) is one file per head board and model image,
`<data>/recordings/<head>-<image>.json`: it describes what the weights on the nodes have seen,
whatever profile was open. So it follows the weights:

* *Save* marks the measurements so far as saved (they survive a reset of the nodes).
* A head that starts again loses what it learned since the last checkpoint. The session sees it
  (the head counts its optimizer steps from 0 again) and takes the measurements that were not
  saved out of the book; with a head that cannot keep its weights, all of them.
* *Forget*, and a deploy that lets the nodes start from the factory weights of their firmware
  (without *keep the weights the nodes hold*), empty the book. A deploy of weights that were
  collected after a training leaves it: those weights hold what the book says.
* *Empty the book…* does it by hand; the weights on the nodes stay.

The page draws the book whether a session is open or not:

* **Tiles**: measurements, samples, windows, the time of all measurements, the longest and the
  shortest measurement (with its number and class) and the mean length with its deviation.
* **Every class**: a bar for its share of the samples, with its samples, windows, measurements
  and time; a class that was not taught yet is listed with "nothing yet".
* **Every measurement**: one bar each in the order they were taken, as high as it was long, in
  the colour of its class, pale while it is not saved; the dashed line is the mean length. *As a
  list* gives the table (when, class, length, samples, windows, loss, saved).
* **The channels**: every channel on an axis of its own (their units differ), and on it every
  class: from its smallest to its largest sample (thin line), its mean minus and plus its
  deviation (thick), its mean (dot). The deviations and means of several measurements of a class
  are pooled over all their samples. Where two classes lie apart on a channel, the model can tell
  them apart by it. *As numbers* gives the table.

A head with a firmware that does not know `measured` (built before 2026-11-25) still gets its
measurements written down: the PC then counts them (the time between its two commands, the
windows the head reported in its stream, the samples as time times rate), marks them *counted by
this PC*, and the page says that the channels need the profile deployed once.

## A change of the classes

A model has one output per class. It cannot grow or lose one: with *+ class* (or *×*) on a profile
that has a model, the model no longer fits. Until 2026-11-25 the page then showed "the profile
needs 16 inputs and 4 outputs" in small letters and *Checks* said "The model has 3 outputs, the
profile names 4 classes", and that *Create the model* in the layer editor was the way out had to
be found. Now a box below the classes says what happened and offers what to do:

* **Create it again for 4 classes**: the layers of the model made anew for the profile as it is
  now; the layer in front of `Softmax` gets its output more. One click (`POST /api/models/define`
  with the layers the model has).
* *Edit its layers first…*: the layer editor, to change something else before. The classes are
  fields in the row of `Softmax` there as well (names, *+ class*, *×*); the layer in front of it
  follows, and the button says *Create the model for 4 classes*.
* *Back to its 3 classes*: the classes that were added go again, and the model fits as it is.
* A model whose layers cannot be read back from its files (a convolution, a recurrent layer of
  a loaded model) gets *Define a model…* instead.

The box also says what the new model means: **its weights start anew.** What the nodes learned
belongs to the model that is on them, stays there until the new one is flashed (*Build and
flash…*), and every class has to be taught again after that, the earlier ones too. The book of
the training is one per model image, so the new model starts an empty one. Renaming a class
changes no model. The same box appears when the sources, the window or the model input were
changed (the model then reads another number of values).

## How the page is drawn and loaded

Measured on 2026-11-25 with headless Chromium on the lab PC, on a session with a CodeCell C6 as
the head (five classes, eleven measurements in the book), the Training section in view; the
answers of the server on a copy of the dashboard with the new code:

| | before | now |
| --- | --- | --- |
| An answer of the server on the page's kept connection (`/api/live`, `/api/models`, a stylesheet) | 44 ms | 0.3 to 1.4 ms (`/api/state`: 48 ms, now 6 ms) |
| The page complete after its address was entered (first content; the check of the profile back) | 358 ms; 551 ms | 197 ms; 277 ms |
| One redraw while the head sends a window (median; the longest; all of 20 s together) | 3.9 ms; 5.1 ms; 127 ms in 39 redraws | 1.0 ms; 2.3 ms; 53 ms in 51 redraws |
| What a window of the head replaces in the page | the whole Training section, 708 elements, 21 times in 20 s | the numbers and bars that changed; no element is replaced |
| Elements in the page | 1,364 | 1,111 (the open section and the boards) |

What was done:

* **The server sends an answer in one piece and does not wait** (`Handler`: `wbufsize`,
  `disable_nagle_algorithm`). Its headers and its body went out as two writes; on a connection
  that is kept (HTTP/1.1), the second waited for the browser to acknowledge the first (Nagle's
  algorithm) and the browser waited with that for more to come (delayed acknowledgement): 44 ms
  for every answer, whatever it took to make. A click that asks the server twice felt it twice.
* **The page changes only what differs** (`morph()` in `static/app.js`). It still draws a section
  as HTML from its state, but brings that HTML into the page node by node: an element that stays
  keeps its place, and with it the pointer over it, the focus, what is being typed, how far a
  list was scrolled and what was unfolded. A bar that is longer in the next picture grows to it
  (`transition`), so the progress of a step and the probabilities move instead of jumping.
  Before, a section whose HTML had changed was replaced as a whole, and the Training section
  changes with every window of the head.
* **The Training section is drawn in parts** (`putParts()`): the controls, the step, the streams,
  the classes, what was recorded, the results. A part whose HTML is the same as last time is not
  looked at; the pictures of what was taught are touched when a measurement was added.
* **Only the open section is drawn**; a folded one costs its line.
* **The page loads its lists side by side** (models, profiles, the last run), shows the boards
  as soon as the server said what there is, and checks the first profile at once. The models of
  the repository, a list for one menu, are fetched beside the rest.
* **A page nobody looks at asks nothing** (`document.hidden`); it catches up when it is back in
  view. What the user does asks at once, also there.
* **The boards are looked for at most once a second** (`Dashboard.availability()`): the state and
  the checks of a profile both need them, and finding them reads some 200 files of the system
  (6 ms). Opening a session looks afresh.
* The head is asked every 0.5 s instead of every 0.7 s (it sends a window every 0.48 s).

**On the running dashboard**, after its server was started again on 2026-11-26 (the same head and
profile, the session opened again, the board lying still), measured on the lab PC and in the
browser pane of the Claude desktop app: `/api/live` with the session (19 KB) in 0.45 ms on a kept
connection; `/api/state` (25 KB) in 1.5 ms when the boards were found within the last second and
in 7.7 ms when they are looked for afresh, which is what the page's question every three seconds
gets; 27 redraws in 10 s of 0.7 ms each (median; the longest 1.5 ms), during which no element of
the Training section was added or taken away and the *Teach* button stayed the element it was.

## When the dashboard is started again

The server keeps the session with the head in its memory, and with it what that session drew: the
loss, the steps and their results, the last predictions. The profiles, the models, the runs and
the book of what was taught are files, and the weights are on the nodes. So starting the server
again costs the session and nothing else. It is needed after a change of its Python files; the
files of the page (`static/`) are read at every request, a reload of the page takes them.

A page that is open meanwhile says *The dashboard does not answer: … The page goes on as soon as
it does*, scrolls to that message once, and takes it away with the first answer. It is not loaded
anew, so the profile stays as it was edited. Its Training section then offers *Connect to the
head* again; the new session finds the head and the book as they were. (A page that is loaded
anew starts with the first shipped profile, as always: the profile that was open is opened again
under *Profiles ▾*.)

Close the session first (*Disconnect*, or `POST /api/live/close`): that tells the head to stop
sending its predictions to the PC (`watch off`). A server that is stopped under an open session
leaves the head sending them to a port nobody listens on, until the next session.

## The questions of the page

*Build and flash…*, *Forget…*, *Flash the nodes…*, deleting a profile, leaving unsaved changes,
*Save as…* and *Empty the book…* ask before they act. Until 2026-11-25 they asked with the
browser's `confirm()` and `prompt()`. The browser pane of the Claude desktop app (and other
browsers built into a program) answers those at once with "cancel" and shows nothing:
*Build and flash…* then did nothing at all, without a word, while *Build only*, which does not
ask, worked. The page now asks in a dialog of its own (`<dialog id="ask-dialog">`, `ask()`), as
the control dashboard does; it answers on *OK*, *Cancel*, Enter and Escape.

A second thing that made buttons unreliable: a section is drawn again when its content changes,
which replaces its buttons, and the Training section changes with every window of the head. A
click whose press and release fall on two different elements is no click. The page therefore
draws nothing while a mouse button is down (`render()`), and catches up on release.

## Defining a model: the layer editor

A model is a list of layers, and every layer has its own settings. *Define a model…* starts with
`Linear`, `ReLU`, `Linear`; *Edit its layers…* starts with the layers of the profile's model.

```text
 #  Layer    Settings                Gives   Parameters
 0  Linear   units 24                24      312        + ↑ ↓ ×
 1  Tanh     no settings             24      –          + ↑ ↓ ×
 2  Linear   units 3 = the classes   3       75         + ↑ ↓ ×
 3  Softmax  always the last layer   3       –
 + Add a layer   Start from: MLP  Convolution  GRU  LSTM   seed of the weights 1
 the model reads 12 values · 387 parameters, 1,548 bytes of weights     Create the model  Cancel
```

Every row has a list for the type of the layer, its settings, `+` (a new layer in front of it), `↑`
and `↓` (its place) and `×` (take it out). After every change the server says what each layer
gives and how many parameters it has (`POST /api/models/preview`), and names, at its row, a layer
that does not fit what comes in. Two things the page keeps right itself: the last layer with
units gives as many values as the profile has classes, and `Softmax` follows it. *Create the
model* writes the model and puts it into the profile; its layers are divided evenly among the
nodes again.

| Layer | Settings | Reads | Gives |
| --- | --- | --- | --- |
| `Linear` | units | a vector | units values |
| `ReLU`, `ReLU6`, `Sigmoid`, `Tanh`, `HardSigmoid`, `HardSwish` | none | anything | the same shape |
| `Conv2d` | filters, kernel: samples, × channels (0: all that come in), stride | the window as an image: planes × samples × channels | filters planes; fewer samples; the channels the kernel leaves |
| `AdaptiveAvgPool2d` | none | an image | the mean of every plane over time: planes × 1 × 1 |
| `Flatten` | none | anything | one vector |
| `Dropout` | rate | anything | the same shape (leaves values out in a training step) |
| `GRU`, `LSTM` | units, *state after every sample* | a sequence: samples × values | its last state (units values), or the state after every sample for a recurrent layer behind it |
| `Softmax` | none | a vector | the probabilities of the classes |

The first layer decides how the model reads the window: a `Conv2d` as an image (1 × samples ×
channels), a `GRU` or `LSTM` as a sequence (samples × channels), anything else as a vector (the
statistics: 2 × channels values; the samples: samples × channels values). A convolution and a
recurrent layer need the samples: with *statistics* as model input the page says so at the layer.
A `Linear` layer behind a convolution needs a `Flatten` in front of it.

Not offered, although the runtime has them: `MaxPool2d` (the model format stores one kernel size
for a pooling layer, so it cannot pool over time alone; found by the test that writes a model of
every offered type), `BatchNorm` (it needs the statistics of a training), `Add` and `Mul` (they
join two branches; this is a chain).

`models.py` writes the files with the exporter's graph builder (`nmcm_common`,
[`doc/exporter.md`](../../../../doc/exporter.md)) and NumPy; PyTorch is not needed. The weights
are random, drawn like PyTorch's defaults (uniform in ±1/√fan-in; a recurrent layer in
±1/√units) from the seed, layer by layer: the same layers and the same seed give the same files.
Changing a layer is a new model with new start weights; what was trained belongs to the old one.
A definition is kept with its model (`meta.json`), as `{"kind": "layers", "layers": [...],
"seed": 1}`. The four short forms of the first version are still read and give the same files as
their layers:

| Kind | Layers | Input |
| --- | --- | --- |
| `mlp` | `Linear`, `ReLU`, …, `Linear`, `Softmax`; the widths of the hidden layers | statistics or samples |
| `conv` | `Conv2d(1, filters, kernel × channels, stride)` over time across all channels, `ReLU`, the mean over time, `Flatten`, `Linear`, `Softmax` | samples |
| `gru`, `lstm` | one recurrent layer over the samples of the window, `Linear` on its last state, `Softmax` | samples; training needs a BPTT window |

How fast each family learns the three movements of the showcase, with the teaching of the firmware
and movements made by a program (`tests/test_sensor_teaching.cpp` describes them; 50 sessions
each, 15 s per class unless said, share of the windows of each movement that got its class):

| Model | Training | still | tilted | shaken | Sessions with every class at 90 % or more |
| --- | --- | ---: | ---: | ---: | ---: |
| `mlp` 16 hidden, statistics | SGD 0.2 | 100 % | 100 % | 100 % | **50 of 50** |
| `conv` 8 filters, kernel 5, stride 2 | SGD 0.2, clip 1.0 | 100 % | 82 % | 74 % | 26 of 50 |
| `conv`, the same | SGD 0.2, no clipping | 100 % | 87 % | 79 % | 20 of 50 |
| `gru` 12 hidden | Adam 0.05, clip 1.0, BPTT 25 | 100 % | 100 % | 69 % | 25 of 50 |
| `lstm` 16 hidden, 30 s per class | SGD 0.5, clip 1.0, BPTT 25 | 96 % | 100 % | 86 % | 35 of 50 |
| `mlp` 16 hidden, samples (`examples/sensors`) | SGD 0.05 | 100 % | 100 % | 37 % | 0 of 50 |

The models that read the samples themselves learn lying still and tilting, and shaking in about
half of the sessions; the statistics of a window say it at once. The page proposes the training
settings of the table when a model of another family than the profile's is created (an MLP, a
convolution, a GRU, an LSTM, by the layers it has); a change of layers within a family keeps the
settings. These are movements made by a program, and the search over settings was short: two
optimizers and five learning rates per kind. Other layers than those of the table (more of them,
other activations, two convolutions) were not taught in sessions: the editor makes them, how
well they learn is open.

## Where every number comes from

| On the page | Comes from |
| --- | --- |
| Sensors and channels of a board | the tables of `boards/<board>/board/sensors.c`, read from the file (`catalog.py`); the part behind a table is `catalog.PARTS` |
| RAM of a node | the control dashboard's rule and budgets (`../control_dashboard/README.md`): arena from `edgeist-plan-model` plus 15 % and 2 KiB, the trainable image (complete on every node), the tables; plus what the sensor application holds besides (`profile_checks.APPLICATION_RAM`: 26 KiB for the windows, the model input and a reply; on the head the kept windows and 1.7 KiB per source that sends its samples) against `cluster_test.py`'s budget of the board |
| Trained weights: keeps them or not | `profile_checks.checkpoint_capacity()`, above; once a node runs, the `capacity=` and `persistent=` of its `info` |
| Layers, cuts, blocks of a model | `edgeist-plan-model describe` (`../control_dashboard/plan_model.cpp`), which reads the model with the runtime |
| The simulated sessions | the table above; `SUGGESTED_TRAINING` in `models.py` |

The budgets are those of the control dashboard, measured with the `train_compare` node firmware;
what really decides is the link step of a build: a firmware that does not fit fails to build.

## Checked on the boards (2026-11-25)

The lab that day: NUCLEO-F767ZI, NUCLEO-H563ZI and FRDM-MCXN947 on the switch, CodeCell C6 and
PSOC Edge E84 AI Kit in the WLAN of the bridge. The two display boards were not in the network,
and nobody moved the sensor boards: what was run is what boards lying on the table can show.

| Profile | Deploy | What ran |
| --- | --- | --- |
| `s1_c6.json` | 76 s (60 s the build) | one class taught for 5 s, recognised; `save`; weights collected (1,292 bytes, the CRC of the board) |
| `s1_c6_psoc_split.json` | 57 s for both | a window through both boards over WLAN in 9.6 ms (median); a class taught for 7 s, loss 0.15, recognised with 86 %; generation 9 committed on both; collected 1,088 bytes from the C6 and 204 from the kit |
| `s1_raw_three_nodes.json` | 70 s for five boards | both sources alive at the head: of 13,498 samples of the C6 42 lost (most while the head started), of 11,482 of the kit none; a window of each source through the three nodes in 0.64 ms; a guided session from the page (three classes, 62 to 64 windows each, checked, saved as generation 3 on the three nodes); `label 0 c6` taught the windows of one source only; collected 832, 0 and 204 bytes |
| the same boards with *fused* sources (one window of 12 channels, a model of 24 inputs defined on the page) | 5 boards | one stream; a window through the three nodes in 0.56 ms; a class taught for 8 s (loss 1.20 to 0.83), recognised in 5 of 5 windows, saved |
| a saved profile of these five boards, the head and then a worker reset through their probes | | the session back 4.4 s and 3.7 s after the reset; the weights (the CRCs of every node) and the checkpoint generation as before; both sources classified as the class taught last |
| an MLP of 78,860 bytes on NUCLEO-F767ZI and NUCLEO-H563ZI, the C6 as source | 3 boards | the page said that the H563 cannot keep the weights (slot 65,408 bytes); the H563 ran with `persistent=0` (its firmware: 65,456); taught for 6 s; `save` refused with the reason; collected 77,312 and 1,548 bytes; the nodes flashed with them; collected again: the same CRCs |
| the same, the H563 reset through its probe | | the head lost the session, had it back 3 s after the reset, every node on the weights of its firmware, and classified again |
| a `conv` and a `gru` model of the form on the CodeCell C6 | | a window in 4.3 ms and in 27 to 31 ms (no FPU); a class taught for 10 s: loss 1.28 to 0.84 and 1.26 to 0.04; recognised in 5 of 5 windows; saved |

**Later that day**, after the layer editor, the deploy from the page and the displays that show
the class only: a new profile was put together on the page as a user would (a name; the CodeCell
C6 as source without its VCNL4040, 6 channels; a model defined in the layer editor,
`Linear(12, 24), Tanh, Linear(24, 3), Softmax`; NUCLEO-F767ZI [0, 2) and NUCLEO-H563ZI [2, 4) as
nodes; no display).

| What | Result |
| --- | --- |
| *Build only* with the profile never saved | saved as `Test_C6_ohne_VCNL4040.json`, three firmwares built, no board touched |
| *Build and flash…* after the class names were changed | the changes saved, built, the three boards flashed and running their parts 62 s after the click; the head on the factory weights, saved as generation 1 |
| *Connect to the head* | head NUCLEO-F767ZI with layers [0, 2) of 2 nodes, the C6 alive as source (2,238 samples received, 23 lost), a window through both nodes in 0.26 ms |
| *Guided session* (6 s teaching, 4 s checking per class) | three classes taught on the nodes (12 to 13 windows each, 17 optimizer steps on the head; loss 1.19 to 0.83, 1.20 to 0.91, 1.37 to 1.15), checked, saved as generation 2 on both nodes; the boards lay still, so only *Ruhe* was recognised (5 of 5 windows) |
| *Collect from the nodes* | 1,248 bytes from the F767 (683 of the 1,152 bytes of its weights changed since the flash) and 300 from the H563 (227 of 288), each with the CRC its node reports |
| What the head sends for the displays | read on UDP 7010: `class<TAB><TAB>Kippen<TAB>36` every 2.4 s (63 of them in the run), and besides them only status lines (`Quelle c6: sendet`, the steps of the session); the page showed `Kippen` and `36 %` as a display would |
| A status line and a result sent from the PC to the CodeCell C6 (its console prints status lines) | `Status: Testzeile vom PC` printed, the result not: it went to the table of results |
| The shipped `s1_c6.json`, opened and flashed without saving it first | saved under its name, the C6 running the showcase again 80 s later |
| *Build and flash…* pressed in the browser pane of the Claude desktop app, where it had done nothing: the page's own dialog, then the deploy (C6 as head, PSOC kit as worker) | the dialog names both boards and what happens to their weights; flashed in 37 s, both run their part. Again with *keep the weights the nodes hold*, after *Save*: the CRCs of both nodes the same before and after (38 s) |
| Four classes taught for 6, 4, 8 and 5 s (API), one for 15 s (*Teach 15 s* pressed), C6 as head with the PSOC kit, the board lying still | the head counted 151, 101, 200, 125 and 375 samples (25 per second), 12, 9, 17, 10 and 31 windows, lengths of 6.032, 4.062, 8.064, 5.001 and 15.015 s, and of every channel its statistics (`accel_z` 8.73 ± 0.02 m/s2, `gyro_x` 0.00 ± 0.014 rad/s, `light` between 322 and 401 lux); the page drew them |
| The nodes flashed again without saving these five | the session saw the head count from 0 and took the five measurements out of the book, with the reason |
| The page with one section open at a time, in the browser pane of the Claude desktop app, against a copy of the dashboard with a stand-in head (clicks by reference in a tab in the background) | a section opened and the others closed; *+ class* brought the box, *Create it again for 4 classes* the model `Linear(16, 16), ReLU, Linear(16, 4), Softmax` and *fits*; no error in the console. Against the running dashboard with its real boards the page was loaded and every section opened in headless Chromium, without a session |
| The dashboard's server started again under a session of its user (2026-11-26): the session closed over the API, the server stopped and started, the saved profile opened and *Connect to the head* pressed in a tab of the browser pane (CodeCell C6 as the head, five classes, eleven measurements that were not saved) | the head the same before and after (the CRC of its weights, 248 optimizer steps, generation 1, 32 kept windows per class) and the summary of the book the same, value for value; the Training section drew the head, its classes and the eleven measurements, no error in the console. *+ class* on that profile brought the box and the new finding under *Checks*, *Back to its 5 classes* took both away. A page that was open while a copy of the dashboard was stopped and started said so, took the message away by itself and connected again (headless Chromium and the pane) |
| A head with the firmware flashed before this change (no `measured`) | the session saw that the head does not count (`counts_measurements` false); what the PC then counts instead, and what the page says, are tested with the stand-in board only |
| The two display boards, flashed as the sinks of that profile (`"sinks": true`, only these two) | built and flashed in 64 s; the Heltec WiFi Kit 8 found its OLED, joined the WLAN and showed the class the C6 sent (its user confirmed it); the MCBSTM32F200 found its display controller and, once its Ethernet cable was plugged in, showed the same class in letters three times the size of the font (confirmed too) |
| Two results sent from the PC for five minutes beside the one the C6 sends itself (`net_status.py --result 93 --stream pc1 --keep 300 Kippen`, and `pc2` with `Schütteln`, 71) | both displays showed three rows, `Ruhe 45 %`, `pc1: Kippen 93 %` and `pc2: Schütteln 71 %`: the MCBSTM32F200 twice the size of the font (read from its RAM), the Heltec in its small font; the dashboard's state held the same rows (`display.rows`); confirmed by a look at both displays. 15 s after the last of the two the MCBSTM32F200 was back at the one class in large letters (its RAM) |

Found on the way: the PSOC kit as a source sent nothing, because lwIP had no UDP control block
left for the datagrams while DHCP held one (`MEMP_NUM_UDP_PCB` was 5, now 7); a cluster with a
node that keeps no checkpoints could not recover after a reset of that node, because going back
to the last checkpoint is refused there (the head now gives every node the weights of its
firmware in that case); and a profile flashed over another one with the same boards did not
come up: the new workers had joined the head of the earlier profile, which was flashed last and
restarted without a word on its streams. The head is flashed first now, it sends its workers a
frame at least once a second, and a worker that hears nothing from its head for 8 s brings its
streams up again.

**Not checked**: on the two displays rows too long for the large letters (the state without a
class was tried by their user later that day, with the C6 without power); the rows and the large
letters are tested on the PC (`tests/test_display_results.cpp`);
a session with movements done by a hand; other boards as nodes or sources (the Raspberry Pi, the
NUCLEO-N657X0-Q from RAM, the ESP32 boards, the Sipeed M0S Dock build, are not flashed from this
page yet); the head reading its own sensors and taking a source besides (`local,psoc:6`: built
and checked by the tests, not run).

## Tests

```bash
PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover -s boards/common/tools/demo_dashboard/tests -v
```

96 tests, none of which touches a board, builds a firmware or sends into the network:

* `test_profiles.py`: the sensor catalogue against the board sources; the profile format (the
  shipped profiles, the normal form, what is refused), what a profile means, the files.
* `test_models.py`: the definitions; a list of layers in its normal form, what every layer gives,
  what does not fit said at its layer; a model of every type the editor offers is one the runtime
  reads; a short form and its layers are the same model; the layers of a loaded model; the store.
* `test_checks.py`: where a board keeps its checkpoints; the shipped profiles fit their boards;
  what is built for each board; every finding; a node that cannot keep the weights; what the
  displays get of a profile (class names, the firmware of a sink).
* `test_displays.py`: the line of a result and the rows a display makes of results, as the tools
  on the PC read and write them (the same cases as the firmware's test).
* `test_link.py`: the answers of the boards; commands among the lines of a stream; weights
  collected from three nodes, with a node of another profile, a node that is taught meanwhile
  and a node that is gone; the steps of a session against a stand-in board
  (`tests/helpers.py`, `FakeNode`: a UDP port of the loopback interface that answers as the
  sensor application does); what a session writes down of every class it taught (the head's
  numbers, the channels with the names of the profile, a measurement from before the session, a
  firmware that does not count, a book that outlives the session and a head that starts again).
* `test_recordings.py`: the book: measurements of a channel pooled, what the page draws, the
  summary following the file, saved measurements and a head that starts again, forgetting.
* `test_api.py`: the server through its HTTP API: a shipped profile opened, rebuilt and saved
  under a new name; models defined, loaded and downloaded; a model layer by layer (preview,
  what is refused, its layers back for a change); a deploy that takes the profile the page shows
  (saved first, the same profile found again, nothing saved when it has errors, flashing refused
  while a board is not connected); what the displays show; a session and the collecting of the
  weights against the stand-in board; what is refused; several requests on one connection (a
  body the server has no use for must not be taken for the next request); the book of a session
  (in the live state, in the checks of a profile, emptied by hand); answers on a kept
  connection that do not wait (twelve of them in less than 0.3 s; with the wait 0.53 s); the
  boards looked for once a second, and afresh for a session; the parts of `deploy.py` that touch
  no board (also: when a deploy empties the book).

The page itself has no automated test. It is tried in a browser: in headless Chromium against a
copy of the dashboard with a stand-in head (what is typed survives a redraw, fields and lists
follow the state, the layer editor, the folds, a change of the classes), and with clicks in the
browser the page is used in.

The tests need the host build and NumPy and are skipped where one is missing. The firmware side
is tested with the runtime on the PC (`tests/test_sensor_streams.cpp`,
`tests/test_sensor_teaching.cpp`, `tests/test_distributed.cpp`, `tests/test_display_results.cpp`)
and on the boards (above).

## Files of the dashboard

```text
build/demo_dashboard/               (--data)
  profiles/<name>.json              a saved profile
  models/<id>/model.hex             a model, its trainable image (model_trainable.hex) and
  models/<id>/meta.json             where it came from: defined, uploaded, repository, collected
  builds/<board>-<job>/             the firmware builds, one per board and job
  builds/labels/<crc>.txt           the names of the classes as a firmware embeds them
  deploys/<time>-<profile>/         a run of deploy.py
  recordings/<head>-<image>.json    the book of what a head was taught with a model
  trash/                            deleted profiles
```

| File | |
| --- | --- |
| `demo_dashboard.py` | the server: the API below, the page in `static/` |
| `profiles.py` | the profile format and the files |
| `catalog.py` | the sensors of the boards, read from their sources |
| `models.py` | defining a model, the model store |
| `profile_checks.py` | the checks, the checkpoint slot of a board, the settings of every build |
| `deploy.py` | builds and flashes a profile |
| `link.py` | the command port of a board, collecting the weights, a session |
| `recordings.py` | the book of a training: the measurements, and what the page draws of them |

## API

| Request | |
| --- | --- |
| `GET /api/state` | the boards (connected or not, sensors, checkpoint slot), this PC, the status lines, what the displays show (`display`), the layer types of the editor with their defaults, a running deploy |
| `POST /api/check` | `{"profile"}`: findings, the numbers of the nodes, `persistent`, the builds, `connected` (the boards of the profile that are missing or cannot be flashed from here), `recorded` (the book of its head and model) |
| `POST /api/divide` | `{"profile"}`: its layers divided evenly over its nodes |
| `GET /api/profiles`, `GET`/`DELETE /api/profiles/<file>`, `POST /api/profiles` | shipped (`?example=1`) and saved profiles (`POST`: `{"profile", "file", "overwrite"}`) |
| `GET /api/models`, `GET /api/models/<id>`, `GET /api/models/<id>/model.hex` | the store; one model with its description and the weights that belong to it; its files |
| `POST /api/models/define` | `{"definition", "profile"}`: a model for the sources, the input and the classes of the profile, with proposed training settings and its family (`mlp/statistics`, ...) |
| `POST /api/models/preview` | `{"definition", "profile"}`: what the definition would give, layer by layer (`output`, `parameters`), and what does not fit (`errors`, each with its layer); nothing is stored |
| `POST /api/models`, `POST /api/models/import`, `GET /api/repo-models` | a model by its two files (base64), or by a path of the repository |
| `POST /api/deploys` | `{"profile", "file", "build_only", "sinks", "keep_weights", "only", "model"}`: the profile is saved first (in `file`, or under a name made from its own) and the answer names the file; without `profile` the saved `file` is taken. Flashing also needs `"confirm": true` and every board connected |
| `GET /api/deploys`, `GET /api/deploys/<id>`, `POST /api/deploys/<id>/stop` | the runs; one with its state and the end of its log |
| `POST /api/live/open`, `GET /api/live`, `POST /api/live/close` | a session with the head of a profile; what it recognises, its steps, the other nodes, and `recorded`: the book (totals, `longest`, `shortest`, `classes` and `channels` with mean, `dev`, `min`, `max`, the `list` of the measurements) |
| `POST /api/recorded/clear` | `{"profile"}`: empties the book of its head and model; the nodes are not touched |
| `POST /api/live/steps` | `{"steps": [{"kind": "teach"\|"check"\|"save"\|"forget", "class", "seconds", "stream"}]}`, `{"guided": true}` or `{"stop": true}` |
| `POST /api/weights/collect` | `{"profile"}`: reads the weights from the nodes and stores them as a model |

## Limits of this version

* A profile is a firmware build per board: a change of job, partners, division or model means
  building and flashing (about a minute for five boards once they were built). Changing it at
  run time would need a firmware that takes its model and its job over the network.
* Every node holds the complete model and the complete trainable image (complete images), so
  the smallest node limits the model, in flash, in RAM and in its checkpoint slot. Partition
  images, with which `train_compare` runs models larger than a board, are not used here.
* One application: sensors. The camera application and the default application are not profiles.
* One session at a time, and one program per head: the head answers a stream (`watch`) to the
  sender of its last command, so `examples/gestures/run.py` or `sensor_teach.py` beside an open
  session take its stream away.
* A source sends 25 datagrams per second without acknowledgement; a lost one is a sample the head
  repeats. Sources and head each run on their own clock; the head takes one sample of each
  source per tick, repeats the newest when none waits and leaves one out when more than three
  wait.
* Sinks are not addressed: every display shows the class of every stream that is sent in its
  network, up to four rows. Two demonstrations in one network share the displays (their streams
  are told apart by sender and name, so each has its row).
* The displays show the class and its probability, nothing else: not what is being taught, not
  the state of the cluster. That is on this page.
* The kept windows are not part of a checkpoint.
* The book counts what was taught through this page. A class taught with another tool
  (`sensor_teach.py`) is in the weights and not in the book; the head keeps the numbers of its
  last measurement only, and loses them with a reset.
* The channels of a measurement are statistics, not samples: the page cannot show a signal over
  time. (`record on` streams every sample of the first stream; the page does not use it.)
* The sensor application trains with the cross entropy of probabilities: a model must end in
  `Softmax`.
