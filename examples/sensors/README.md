# Sensors as a data source: the sensor application

`EDGEIST_BOARD_APP=sensors` turns the sensors of a board into the data of Edgeist: the board
samples them, runs a model on windows of the samples and learns on the board, with classes that you
give it over the network while the sensors see what the class means. Boards with sensors: the PSOC
Edge E84 AI Kit ([`boards/psoc-edge-e84-ai/README.md`](../../boards/psoc-edge-e84-ai/README.md):
16 channels of motion, magnetic field, pressure, humidity, microphones and radar; its model is
[`psoc_edge_e84_ai/`](psoc_edge_e84_ai), `Linear(400, 16)`, ReLU, `Linear(16, 3)`, made like the one
below with `--layers 400,16,3`), the
Microbots CodeCell C6 ([`boards/codecell-c6/README.md`](../../boards/codecell-c6/README.md):
accelerometer and gyroscope of a BNO085, light and proximity of a VCNL4040) and the NXP
FRDM-MCXN947 ([`boards/frdm-mcxn947/README.md`](../../boards/frdm-mcxn947/README.md): temperature
of its P3T1755DP and its touch pad, 2 channels, so the model below takes windows of 100 samples,
4 s, and predicts every 2 s).

```bash
EDGEIST_ESP_BUILD_DIR=$PWD/build/codecell-c6-sensors boards/codecell-c6/tools/idf.sh -D EDGEIST_BOARD_APP=sensors -p /dev/ttyACM0 flash
python3 boards/common/tools/sensor_teach.py 192.168.178.96 info
python3 boards/common/tools/sensor_teach.py 192.168.178.96 watch --time 10      # what it recognises
python3 boards/common/tools/sensor_teach.py 192.168.178.96 label 1 --time 15    # teach class 1 for 15 s
python3 boards/common/tools/sensor_teach.py 192.168.178.96 save                 # keep it across resets
```

[`examples/gestures`](../gestures/README.md) is a showcase built on it: a board learns three
movements one after the other, and the displays in the network show the class by its name.

One board can do all of it, as above. The work can also be spread
([several boards](#several-boards-sources-nodes-a-cluster) below): boards that only read their
sensors and send the samples, and boards that share the layers of the model. The demo dashboard
([`boards/common/tools/demo_dashboard`](../../boards/common/tools/demo_dashboard/README.md)) puts
such a configuration together on a web page, builds and flashes it and leads through the teaching.

## How it works

```text
 board_sensors_read() ──► 25 samples/s ──► ring of the last `steps` samples
   (edgeist_sensors.h:        │                        │ every steps/2 samples
    the board's drivers)      │ record on              ▼
                              ▼                window: steps x channels, each value divided
                     "s <ms> v0 v1 ..."        by the typical magnitude of its channel
                     to the laptop                    │  model input: the samples, or the mean
                                                      │  and the deviation of every channel
                                                      ▼
                                        model (inference) ──► class, probabilities
                                                      │          "pred ..." (watch on), a status
                                                      │          line when the class changes
                                    label <k> on ──►  ▼
                                        train_sample(window, class k), and a kept window of
                                        every class taught before; SGD step per micro batch
                                                      │
                                              save ──► checkpoint (A/B slots in flash)
```

* **Board side** (hardware, no Edgeist code): `edgeist_sensors.h` lists the channels of the sensors
  that answered (name, unit, typical magnitude) and gives the newest value of each. The CodeCell C6
  implements it in `boards/codecell-c6/board/sensors.c` with the common drivers
  `boards/common/drivers/bno085` and `vcnl4040`, the PSOC Edge E84 AI Kit in
  `boards/psoc-edge-e84-ai/board/sensors.c`, the FRDM-MCXN947 in
  `boards/frdm-mcxn947/board/sensors.c` (the temperature sensor on its I3C controller used as I2C
  bus, the touch pad on its TSI); every other board has none
  (`boards/common/firmware/sensors_none.c`).
* **Edgeist side** (`boards/common/app/app_sensors.cpp`): samples all channels at
  `EDGEIST_BOARD_SENSOR_RATE_HZ` (25), keeps the last `steps` samples, builds the model input from
  this window and runs the model every `steps / 2` samples. What the model gets
  (`EDGEIST_BOARD_SENSOR_INPUT`, [the model input](#the-model-input-samples-or-statistics) below):
  with `samples`, the default, every value in time order (the channels of the oldest sample
  first), and `steps` follows from the model: inputs / channels; with `statistics` the mean and the
  standard deviation of every channel over the window, and `steps` is
  `EDGEIST_BOARD_SENSOR_WINDOW` (25). Each value is divided by the typical magnitude of its channel.
* **Commands** come as UDP lines on `EDGEIST_BOARD_COMMAND_PORT` (7012) through the network layer
  (`edgeist_net_command()`, `edgeist_net_reply()`; [`doc/networking.md`](../../doc/networking.md)),
  and are answered to the sender:

| Command | Answer, effect |
| --- | --- |
| `info` | what the board is and holds: `info board=... role=alone node=0/1 layers=0-4 model=e11100cf trainable=1292 own=1292 crc=80d71958 generation=1 persistent=1 capacity=524208 training=1`, then what it samples: `channels=accel_x:m/s2,... rate=25 steps=25 hop=12 classes=3 updates=0 input=samples rehearsal=13 kept=0,11,0 fusion=fused streams=c6:8 sources=local:8:sensors cluster=up`, and `labels=Ruhe,Kippen,Schütteln` when the classes have names ([the fields](#what-info-says) below) |
| `weights <offset> <bytes>` | bytes of the board's trainable image (at most 448 at a time), as hex: `weights 0 448 3f1a...` |
| `sources` | what arrived of every source: `sources strangers=0 c6:6:alive:received=2274:lost=42:late=0:repeated=0:skipped=3:mismatched=0 ...` |
| `watch on` / `watch off` | every prediction: `pred class=2 p=0.403 scores=0.343,0.254,0.403 window=17 us=3519`; while teaching also `train class=1 loss=0.765 windows=5 updates=2` (a micro batch: its mean loss and its samples, the kept windows of other classes included) |
| `label <k>` / `label off` | the following windows train the model with class k, each together with one kept window of every class taught before ([teaching](#teaching-one-class-after-the-other-rehearsal) below): micro batches of `EDGEIST_BOARD_BATCH_SIZE` (5) samples, with `EDGEIST_BOARD_LEARNING_RATE`. Answer: `ok label 1`, with the name when the class has one: `ok label 1 (Kippen)`. `label <k> <stream>` takes the windows of one stream only |
| `save` | the trained weights as a new checkpoint generation, in a cluster on every node: `ok saved generation 1`; `error ...` with the reason when a node cannot keep them |
| `forget` | the factory weights again, in a cluster on every node (the checkpoints stay until the next `save`); the kept windows go as well |
| `measured` | the measurement that is open or was closed last, that is what the board took between `label <k>` and `label off`: `measured id=3 class=1 open=0 ms=15015 windows=31 rehearsed=62 rate=25 streams=local:8:375` (its number since the board started, its class, its length, the windows of the class that were trained and the kept ones along, and of every taught stream its channels and its samples); `measured id=0` when nothing was taught since the start. The head, or the board alone (`sensor_teach.py <board> measured` prints it with the four statistics below) |
| `measured mean` / `dev` / `min` / `max` `[<stream>]` | one statistic of every channel of a taught stream over the samples of that measurement, in the unit of the channel: `measured id=3 stat=mean stream=local samples=375 values=4.03113,1.49205,8.73192,...` (five decimals) |
| `record on` / `record off` | every sample: `s <ms> <value> <value> ...` (`sensor_teach.py record` writes a CSV) |

The predicted class of every stream goes into the network as a **result**
(`edgeist_net_result()`: a UDP broadcast to port 7010 with the line
`class<TAB>stream<TAB>label<TAB>per cent`), when it changes and again every two seconds; a change
also goes to the console. The MCBSTM32F200 and the Heltec WiFi Kit 8 show the newest result on
their displays, and nothing else: `Klasse 1` and `46 %`, with [names](#names-of-the-classes)
`Kippen` and `93 %`, in large letters (a name of up to 12 characters keeps them large on the
smaller display); with several streams a row each, `c6: Kippen 93 %`. A display forgets a class it
did not hear of for ten seconds. What happens to the sources and to the cluster (`Quelle c6:
keine Daten`, `Verbund: bereit`) are status lines: the dashboards list them, the displays do not
show them. Until 2026-11-25 the class was a status line itself (`Sensoren: Kippen 93 %`) and the
displays showed every status line.

### What `info` says

| Field | |
| --- | --- |
| `role` | `alone` (the board runs the whole model), `head` (node 0 of a cluster), `worker`, or `source` (it only sends its samples; a source says `name=`, `target=`, `sent=`, `failed=` and nothing of a model) |
| `node`, `layers` | its node number of how many, and the layers it runs: `node=1/3 layers=1-2` is layer 1 |
| `model` | the CRC-32 of the model image, by which a tool knows which model the board runs |
| `trainable`, `own`, `crc` | the bytes of its trainable image; how many of them its own layers train; the CRC-32 over those, in the order of the layers (weights, then bias): what a tool that read them with `weights` compares |
| `generation`, `persistent`, `capacity` | its checkpoint generation; whether it can keep the weights at all; the largest trainable image a checkpoint slot of the board holds |
| `streams`, `sources`, `fusion`, `cluster` | head and board alone: the windows it builds (`name:channels`), where their samples come from (`name:channels:sensors\|alive\|silent`), and whether the session with the workers stands |
| `kept` | the windows it keeps of every class |

A worker answers `info` and `weights` only; the head of its cluster takes the other commands.

## The model input: samples or statistics

| `EDGEIST_BOARD_SENSOR_INPUT` | The model gets | Model inputs | A window is |
| --- | --- | --- | --- |
| `samples` (default) | every value of the window, in time order | steps x channels | inputs / channels samples |
| `statistics` | of every channel its mean over the window, then of every channel its standard deviation | 2 x channels | `EDGEIST_BOARD_SENSOR_WINDOW` samples (25: one second) |

With the samples themselves a small model learns in seconds what is in their mean: how the board
lies, how bright it is. It does not learn a movement such as shaking, whose mean is that of lying
still and whose phase differs from window to window. The standard deviation says how much a
channel moves whatever the phase, so with `statistics` a model of a few hundred parameters tells
lying still, tilting and shaking apart after 15 s of each. `tests/test_sensor_teaching.cpp` runs
both on the PC, with the runtime and on samples it makes itself (numbers in
[`examples/gestures/README.md`](../gestures/README.md)). The code is
`boards/common/app/sensor_window.hpp`.

## Teaching one class after the other: rehearsal

You teach `label 0`, then `label 1`, then `label 2`. Stochastic gradient descent on windows of one
class only moves the model towards that class for every input: without a counterweight the class
taught last wins everywhere, and the first one is lost (in the test: lying still, taught first, is
recognised in none of its windows afterwards). So the application keeps the newest windows of
every class it was taught, and while a class is taught it trains, with every new window, one kept
window of each other class as well. Every optimizer step then sees all classes, as a shuffled data
set would give them.

* `EDGEIST_BOARD_SENSOR_REHEARSAL_BYTES` (32768) is the RAM for the kept windows, shared by the
  classes: at most 32 windows per class, fewer when a window is large (with 200 inputs and 3
  classes: 13). `0` turns rehearsal off; `info` says how many are kept (`rehearsal=13`).
* The windows live in RAM. After a reset the classes are still known (the weights are in the
  checkpoint), but teaching another class then needs the earlier ones taught again, a few seconds
  each. `forget` empties them.
* The learning rate: `EDGEIST_BOARD_LEARNING_RATE` is shared with the other applications (0.01).
  With `statistics` the inputs are few and of the order of 1, and teaching in seconds needs about
  0.2 (the test: 0.1 to 0.5 work).

## Names of the classes

`EDGEIST_BOARD_LABELS=<file>` names the classes, one per line (UTF-8), as in the camera
application; without it, a `labels.txt` next to the model is taken, and without that the classes
are numbers. The names are embedded in the firmware; they appear in the status line, in the answer
to `label`, in `info`, and on the console at start (`Sensors: class 1 is "Kippen"`).

## Several boards: sources, nodes, a cluster

A board has one of two jobs (`EDGEIST_BOARD_SENSOR_ROLE`):

* A **source** reads its sensors and sends every sample to the board at
  `EDGEIST_BOARD_SENSOR_TARGET`. It runs no model and keeps nothing.
* A **node** (the default) runs the model. Alone it runs every layer. With `EDGEIST_BOARD_PEERS`
  it is a node of a cluster, as in the default application: node 0, the **head**, takes the
  samples, builds the windows and leads the other nodes, the **workers**, through every inference
  and every training step; each node computes its layers (`EDGEIST_BOARD_SPLIT`) and trains and
  keeps their weights. `save` is a two-phase commit on every node, `forget` gives every node the
  weights of its firmware again.

| Setting | Default | |
| --- | --- | --- |
| `EDGEIST_BOARD_SENSOR_ROLE` | `node` | `node` or `source` |
| `EDGEIST_BOARD_SENSOR_NAME` | | up to 8 characters: the name a source sends its samples under; the name of a node's own sensors where the streams are named |
| `EDGEIST_BOARD_SENSOR_TARGET` | | source: the IPv4 address of the board that processes its samples |
| `EDGEIST_BOARD_SENSOR_CHANNELS` | all | the channels of this board that are used, by name: `accel_x,accel_y,accel_z` |
| `EDGEIST_BOARD_SENSOR_SOURCES` | `local` | node: where its samples come from, in the order of the model input: `local` (its own sensors) and `<name>:<channels>` for a source, as `local,psoc:6` or `c6:6,psoc:6` (at most 4) |
| `EDGEIST_BOARD_SENSOR_FUSION` | `fused` | several sources: `fused` (their channels side by side are one window, with one class) or `separate` (one window per source, each through the same model; they need the same number of channels) |
| `EDGEIST_BOARD_SAMPLE_PORT` | 7014 | UDP port of the samples |
| `EDGEIST_BOARD_OPTIMIZER` | `sgd` | `sgd`, `momentum` or `adam` |
| `EDGEIST_BOARD_BPTT_WINDOW` | 0 | time steps the backward pass covers in LSTM and GRU layers; a model with such layers cannot be trained with 0 |
| `EDGEIST_BOARD_CLIP_NORM` | `0.0` | largest L2 norm of the gradient of a micro batch (with a decimal point); 0.0: not limited |
| `EDGEIST_BOARD_FROZEN_PREFIX` | 0 | train only the layers from this one on |

All nodes of a cluster need the same model and the same training settings; the head alone needs
the sources and the rehearsal. The demo dashboard writes these settings for every board of a
profile.

**The datagram of a sample** (`boards/common/app/sensor_streams.hpp`), one per sample, to UDP
port 7014 of the node, all numbers little-endian:

| Offset | Bytes | |
| ---: | ---: | --- |
| 0 | 4 | `EGSM` |
| 4 | 1 | version, 1 |
| 5 | 1 | n: the number of channels, 1 to 16 |
| 6 | 2 | flags; bit 0: a sensor could not be read for this sample |
| 8 | 4 | sequence: one more with every sample |
| 12 | 4 | time of the sample on the source's clock, ms |
| 16 | 8 | the name of the source, filled up with zero bytes |
| 24 | 4n | the value of every channel, float32, in its unit |
| 24 + 4n | 4n | the typical magnitude of every channel: the node divides by it |

A datagram describes itself, so the node needs no table of the source's channels; what the build
of the node fixes is the name of every source and how many channels it sends. Nothing is
acknowledged: with 25 samples per second a lost datagram is a sample the node repeats.

**Two clocks.** A source samples on its clock, the node builds its windows on its own, one
sample of every source per tick. Between them every source has a queue on the node (`SampleFifo`,
8 samples): when none waits at a tick, the node takes the newest sample again; when more than
three wait (the source's clock runs ahead, or a burst came after a pause), the oldest ones are
left out, so that the node is never more than three samples behind a source. A source without a
sample for a second is *silent*: a window that needs it starts again when it is back, and a
status line says so (`Quelle psoc: keine Daten`). `sources` counts what happened.

**A node that goes away.** When a worker does not answer, the head stops classifying, says
`Verbund: getrennt`, brings every stream up again and starts the session anew (`Verbund: bereit`).
Every node then takes the weights of its last checkpoint: a worker that was reset has them
anyway, and the layers of the nodes must fit each other. What was taught since the last `save`
is lost in that case. A board that is reset says nothing on its TCP streams, and a worker has
nothing to send that would find out; so the head sends every worker a frame at least once a
second (one that changes nothing, when no window went through them), and a worker that hears
nothing from its head for 8 s brings its streams up again. A head answers commands while it
waits for its workers (`info`: `cluster=down`); a worker that is connecting answers between two
tries of 5 s.

**A board that cannot keep the weights.** A checkpoint slot of the board must hold the trainable
image (in a cluster the complete one, on every node). Where it does not, the board runs the model
all the same: it starts from the weights of its firmware, says `persistent=0`, and `save` is
refused with the reason. The trained weights can be read from the nodes (`weights`; the demo
dashboard's *Collect from the nodes*) and flashed as the weights of a firmware. A cluster with
such a node has no checkpoint to go back to after a node was lost: every node then takes the
weights of its firmware.

Run on the boards on 2026-11-25 (numbers in the
[demo dashboard's README](../../boards/common/tools/demo_dashboard/README.md#checked-on-the-boards-2026-11-25)):
the CodeCell C6 and the PSOC Edge E84 AI Kit as two nodes of one model over WLAN (a window in
9.6 ms); both as sources of a NUCLEO-F767ZI that leads a NUCLEO-H563ZI and a FRDM-MCXN947 (a
window in 0.64 ms).

## The model

`model.hex` and `model_trainable.hex` here are a small MLP for the 8 channels of the CodeCell C6 and
windows of 25 samples (1 s at 25 Hz): `Linear(200, 16)`, ReLU, `Linear(16, 3)`, `Softmax`, with
random factory weights (13 KB), made with

```bash
build/host-release/examples/distributed_host/edgeist-make-mlp-model --layers 200,16,3 --seed 1 \
    --model examples/sensors/model.hex --trainable examples/sensors/model_trainable.hex
```

The build takes it unless `EDGEIST_BOARD_MODEL` names another one. Any model with
`channels x steps` inputs and 2 to 64 outputs fits: more classes (`--layers 200,16,5`), a longer
window (`--layers 400,16,3` for 2 s), or a model trained on the PC from recorded data and exported
with `nmcm`. The meaning of the classes is only what you teach.

## Measured on 2026-11-20 (CodeCell C6, laptop on the router's Ethernet, board on its WLAN)

* Reading all 8 channels: 1.0 ms; sampling at 25.0 Hz (101 samples in 4.00 s).
* Lying still on the desk: acceleration 9.56 m/s² in magnitude, nearly all of it on z (9.52;
  gravity, with the offset of the uncalibrated accelerometer), rotation 0 ± 0.04 rad/s, light
  25.7 lux, proximity 1 to 3 counts.
* One window through the model: 3.5 ms (software floating point).
* Teaching class 2 for 8 s (lying still): losses of the micro batches 1.500, 1.259, 1.097; the
  prediction went from class 0 (the factory weights) to class 2. `save` wrote generation 1; after a
  reset the board loaded it and predicted class 2 at once; `forget` brought back class 0.
* The status lines of a change of class arrived at the laptop.

What the classes stand for in practice (lying, tilted, shaking; dark, bright; near, far) is for you
to teach: the board in the hand, `label 0` while it lies still, `label 1` while you tilt it,
`label 2` while you shake it, then `watch`.
