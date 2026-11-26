# The dashboards: Edgeist from a browser

Edgeist is used in two ways. **By hand**, every step is a command or a call that you write
yourself: design a model in PyTorch, export it, link the files into a firmware, call the runtime.
That way is described on the landing page of the repository and, with four complete examples, in
[`examples/own_model`](../examples/own_model/README.md). It works with any hardware and needs
nothing of what this page describes.

**With a dashboard**, a web page on the PC does these steps for boards that are connected to it:
it writes the model files, plans the memory of every board, builds and flashes the firmware,
talks to the boards while they train, and shows what they answer. The dashboards are tools of a
lab with the boards of this repository. They sit on top of the same exporter, the same runtime and
the same firmware, and they add nothing that the boards compute: every inference, every
training step and every checkpoint is done by a board, as it is by hand.

```text
                       by hand                                  with the demo dashboard
 model                 a PyTorch module, trained on the PC      layers chosen on the page, random start weights,
                                                                or model files you bring
 export                nmcm (Python or command line)            the same graph builder of nmcm, called by the page
 memory                MemoryPlanner::estimate, edgeist-desktop the same planner, for every board of the profile
 firmware              your application, or EDGEIST_BOARD_APP   the sensor application, configured, built and
                                                                flashed for every board ("Build and flash")
 data                  whatever your application reads          the sensors of the boards, live
 retraining            train_sample() in your loop              the same call on the board, started by "Teach"
 keeping the weights   CheckpointManager::commit                the same, by "Save"; "Collect from the nodes"
 result                your printf, your display                the page, and boards with a display
```

## Which dashboard for what

Three pages, each a Python program of its own, each on its own port; all three can run at once.

| | Demo dashboard | Control dashboard | Showcase dashboard |
| --- | --- | --- | --- |
| For | putting a demonstration together and teaching it: boards with sensors as data sources, one model divided by layers among the boards that run it, boards with a display as data sinks | configuring a test: a model, the boards that run it, the layers of each; whether every node fits its board; the time of a sample; building the test and running it | watching a running showcase: the nodes in the network, the model, who infers and who retrains, the training as it happens |
| Start | `python3 boards/common/tools/demo_dashboard/demo_dashboard.py` | `python3 boards/common/tools/control_dashboard/control_dashboard.py` | `python3 boards/common/tools/edgeist_dashboard.py` |
| Open | `http://127.0.0.1:8092` | `http://127.0.0.1:8091` | `http://127.0.0.1:8090` |
| Touches a board | only with *Build and flash*, a session and *Collect from the nodes*, each after a click | only with *Run on the boards*, after a confirmation | never: it listens |
| The model comes from | the layer editor of the page, the model store, or two files (`model.hex`, `model_trainable.hex`) | a case of [`examples/train_compare`](../examples/train_compare/README.md), or two files | the run it shows ([`examples/showcase`](../examples/showcase/README.md)) |
| Described in | [`boards/common/tools/demo_dashboard/README.md`](../boards/common/tools/demo_dashboard/README.md); in German, step by step with pictures: [`de/edgeist_demo_dashboard_kurzanleitung.pdf`](de/edgeist_demo_dashboard_kurzanleitung.pdf) | [`boards/common/tools/control_dashboard/README.md`](../boards/common/tools/control_dashboard/README.md) | [`examples/showcase/README.md`](../examples/showcase/README.md), "The dashboard" |

## What they need

* The host build of the repository: `cmake --preset host-release && cmake --build --preset
  host-release` (the pages plan memory with a small program on the runtime library).
* Python 3 with numpy. No PyTorch, no web framework, no download: the servers are Python's
  standard library and the pages load nothing from the internet.
* The toolchains and flash tools of the boards you want to build for and flash
  ([`boards/README.md`](../boards/README.md), "Build" and "The lab at a glance").
* A **lab file** that names your boards: which board is on which probe or serial port and has
  which address. The shipped ones are `examples/train_compare/lab_mixed.json` (every board of
  the repository) and `lab_5boards.json` (the five Ethernet boards). Their probe serial numbers
  and MAC addresses are placeholders. Your own go into `examples/train_compare/lab.local.json`,
  which Git ignores and every tool lays over the lab files (copy `lab.local.json.example`;
  `boards/common/tools/lab_file.py`).
* The boards in one network with the PC, for everything beyond building: they announce
  themselves (UDP 7007) and the pages find them by that.

Looking, configuring and checking touch no board. A page asks before it flashes.

## A first run with the demo dashboard

The gesture showcase is shipped as profiles: a board learns three movements from its own motion
sensor, one after the other, and displays in the network show what it recognises
([`examples/gestures`](../examples/gestures/README.md)).

1. Start the dashboard and open `http://127.0.0.1:8092`. The boards of the lab file are on the
   left: online, on USB, or not available.
2. *Profiles* > *Open*: the shipped profile *S1: gestures on the CodeCell C6*
   (`examples/gestures/profiles/s1_c6.json`: everything on that one board), or a new profile.
   The nine sections of a profile are in the order they are filled in: *Profile*, *Data
   sources*, *Model*, *Processing nodes*, *Data sinks*, *Checks*, *Deploy*, *Training*,
   *Weights*.
3. *Data sources*: tick the sensor channels. *Model*: the classes and the model; *Define a
   model…* opens the layer editor (`Linear`, `Conv2d`, `GRU`, `LSTM`, activations, pooling,
   `Flatten`, `Dropout`). *Processing nodes*: the boards that run it and the layers of each, with
   the RAM its part needs against what the board has.
4. *Checks* names every error with its numbers. *Deploy* > *Build and flash…* builds the
   firmware of every board of the profile and flashes it, after a question.
5. *Training* > *Connect to the head*, then *Teach* a class while you show it to the sensor,
   *Check* it, and *Save*: a checkpoint on every node.
6. *Weights* > *Collect from the nodes* reads the trained weights back to the PC as a model of
   the store.

The German short guide goes through one whole run with a profile of your own, with pictures of
the page.

## From the page to your own code

What a dashboard produces are the things you would have written by hand, so one way leads into
the other:

* **The model files** of the page are ordinary Edgeist files (`<data>/models/<id>/model.hex`
  and `model_trainable.hex`; `<data>` is `build/demo_dashboard` unless `--data` names another
  folder): `edgeist-desktop` and `nmcm_checker` read them, and a firmware of your own links
  them in
  ([`examples/own_model`](../examples/own_model/README.md), step 5). In the other direction,
  a model you exported by hand is given to the page as its two files.
* **The firmware** a page builds is the board firmware of this repository with settings
  (`-DEDGEIST_BOARD_APP=sensors`, the model files, the arena, the node's layers and partners):
  *Checks* lists them for every board, and each run keeps the output of every configure, build
  and flash (`<data>/deploys/...`). The same build from a terminal:
  `python3 boards/common/tools/demo_dashboard/deploy.py --profile <file> --build-only`.
* **The application** on the boards is the sensor application
  ([`examples/sensors`](../examples/sensors/README.md), `boards/common/app/app_sensors.cpp`): its
  training loop is the `begin_micro_batch()` / `train_sample()` / `apply_updates()` of the
  landing page, fed with windows of live sensor values. It is the place to read when your own
  application shall learn from a sensor.
* **A test** of the control dashboard runs the steps of
  [`examples/train_compare/cluster_test.py`](../examples/train_compare/README.md), which is the
  same from a command line.

## What the dashboards are not

* Not needed to use Edgeist, and not a part of a firmware: nothing on a board depends on them.
* Not for arbitrary hardware: they know the boards of this repository by their board
  directories and by the lab files. A board of your own becomes available to them when it is a
  board of the repository ([`boards/README.md`](../boards/README.md), "Adding a board") and
  stands in the tables of the tools; by hand it needs neither.
* The demo dashboard runs one application, the sensor application, with models that are a chain
  of layers and end in `Softmax`; every node holds the complete model. The control dashboard
  runs the cases of `train_compare`. Their READMEs list the limits of each
  ("Limits of this version").
* Not a training on the PC: the page only writes model files. A model that shall start from
  trained weights is trained in PyTorch and exported, by hand.

What was checked on boards, and what was not, is in the READMEs of the dashboards and in
[`verification.md`](verification.md), row "Lab tools".
