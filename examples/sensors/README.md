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
| `info` | `info board=... channels=accel_x:m/s2,... rate=25 steps=25 hop=12 classes=3 generation=1 updates=0 training=1 input=samples rehearsal=13`, and `labels=Ruhe,Kippen,Schütteln` when the classes have names |
| `watch on` / `watch off` | every prediction: `pred class=2 p=0.403 scores=0.343,0.254,0.403 window=17 us=3519`; while teaching also `train class=1 loss=0.765 windows=5 updates=2` (a micro batch: its mean loss and its samples, the kept windows of other classes included) |
| `label <k>` / `label off` | the following windows train the model with class k, each together with one kept window of every class taught before ([teaching](#teaching-one-class-after-the-other-rehearsal) below): micro batches of `EDGEIST_BOARD_BATCH_SIZE` (5) samples, SGD with `EDGEIST_BOARD_LEARNING_RATE`. Answer: `ok label 1`, with the name when the class has one: `ok label 1 (Kippen)` |
| `save` | the trained weights as a new checkpoint generation: `ok saved generation 1` |
| `forget` | the factory weights again (the checkpoints stay until the next `save`); the kept windows go as well |
| `record on` / `record off` | every sample: `s <ms> <value> <value> ...` (`sensor_teach.py record` writes a CSV) |

A change of the predicted class goes to the console and, as a status line, into the network:
`Sensoren: Klasse 1 46 %`, or with [names](#names-of-the-classes) `Sensoren: Kippen 93 %`. The
MCBSTM32F200 and the Heltec WiFi Kit 8 show it on their displays; with a name of up to nine
characters the line fits a row of the smaller one (25 characters).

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
